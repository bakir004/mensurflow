#!/usr/bin/env python3
"""Serves the observability dashboard, runs `observe` (and the PyTorch runner) for it, and stores every
result in the team's shared database.

    python3 -m venv observability/.venv
    observability/.venv/bin/pip install -r observability/requirements.txt   # + requirements-bench.txt for PyTorch
    observability/.venv/bin/python observability/serve.py --migrate         # once: create the tables
    observability/.venv/bin/python observability/serve.py                   # http://localhost:8765

The database is the Neon Postgres in the repository's .env (DATABASE_URL). Without it, or without the
psycopg driver, results go to observability/results/local.db, which only this computer sees.

Runs never overlap: every request that measures something becomes a job in one queue, run by one
worker thread, so two measurements never share the machine. The page follows a job's progress over
Server-Sent Events (GET /api/jobs/<id>/events).
"""

import argparse
import hashlib
import json
import os
import platform
import queue
import re
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from store import PEOPLE, compress_trace, load_env, open_store

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WEB = HERE / "web"
PROGRAMS = HERE / "programs"
TUNING_FILE = HERE / "results" / "tuning.txt"  # the auto-tuner's results file; `observe tune` extends it
LOCAL_DB = HERE / "results" / "local.db"
CANDIDATES = ["build/observability/observe", "build-trace/observability/observe",
              "build/observability/Release/observe.exe", "build/observability/observe.exe"]

# How each column of the Kernels table runs: the device, which binary (observe_scalar is the library
# built without auto-vectorization), and the thread count (None: the Threads setting).
MODES = {
    "cpu_seq": {"device": "cpu:0", "scalar": True, "threads": 1, "label": "sequential"},
    "cpu_simd": {"device": "cpu:0", "scalar": False, "threads": 1, "label": "SIMD"},
    "cpu_threaded": {"device": "cpu:0", "scalar": False, "threads": None, "label": "threaded SIMD"},
    "metal": {"device": "metal:0", "label": "Metal"},
    "mps_graph": {"device": "metal:0", "label": "MPSGraph"},
    "cuda": {"device": "cuda:0", "label": "CUDA"},
    "vulkan": {"device": "vulkan:0", "label": "Vulkan"},
}
# Ops whose Metal kernel is an MPSGraph (src/backends/metal/backend.mm); the other Metal kernels are
# our own shaders. A metal:0 result goes to the MPSGraph or the Metal column accordingly.
MPSGRAPH_OPS = {"dot", "add", "sub", "mul", "div"}
SIZE_LABELS = ("small", "medium", "large")


def size_for(op, label):
    """The runner's size for a size label, by what the op's size means."""
    k = SIZE_LABELS.index(label) if label in SIZE_LABELS else 1
    unit = op["unit"]
    if unit.startswith("sequence"):
        return [64, 256, 1024][k]
    if "batch" in unit:
        return [16, 64, 256][k]
    if unit.startswith("matrix"):
        return [64, 256, 1024][k]
    return [1 << 14, 1 << 20, 1 << 24][k]


def find_binary(explicit):
    if explicit:
        return Path(explicit).resolve()
    for candidate in CANDIDATES:
        path = ROOT / candidate
        if path.exists():
            return path
    sys.exit("observe binary not found; build it (cmake --build build --target observe) or pass --bin")


class Cancelled(Exception):
    pass


class Runner:
    """Runs the observe binaries and the PyTorch runner. One process at a time (the job worker)."""

    def __init__(self, binary):
        self.binary = binary
        self.scalar = binary.with_name(binary.name.replace("observe", "observe_scalar", 1))
        self.listing = None
        self.listing_stamp = None
        self.process = None  # the running process, so a stop request can end it

    def stamp(self):
        return tuple(b.stat().st_mtime if b.exists() else None for b in (self.binary, self.scalar))

    def run(self, command, threads=None, on_progress=None, cancelled=None):
        """Runs `command`, returns its stdout as JSON. Lines "@progress {json}" on stderr go to
        on_progress as they arrive."""
        env = dict(os.environ)
        if threads:
            env["OMP_NUM_THREADS"] = str(threads)
            env["MENSURFLOW_TORCH_THREADS"] = str(threads)
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                   env=env, cwd=str(ROOT))
        self.process = process
        stderr_lines = []

        def read_stderr():
            for line in process.stderr:
                if line.startswith("@progress ") and on_progress:
                    try:
                        on_progress(json.loads(line[10:]))
                    except json.JSONDecodeError:
                        pass
                else:
                    stderr_lines.append(line)

        reader = threading.Thread(target=read_stderr, daemon=True)
        reader.start()
        stdout = process.stdout.read()
        process.wait()
        reader.join(timeout=5)
        self.process = None
        if cancelled and cancelled():
            raise Cancelled()
        try:
            return json.loads(stdout)
        except json.JSONDecodeError:
            text = "".join(stderr_lines).strip() or stdout.strip()[:500]
            return {"fatal": f"{Path(command[0]).name} exited with {process.returncode}: {text[-800:]}"}

    def observe(self, args, threads=None, scalar=False, **kwargs):
        binary = self.scalar if scalar else self.binary
        if not binary.exists():
            return {"fatal": f"{binary.name} not built (cmake --build build --target {binary.stem})"}
        return self.run([str(binary), *args], threads, **kwargs)

    def torch(self, args, threads=None, **kwargs):
        return self.run([sys.executable, str(HERE / "bench" / "torch_bench.py"), *args], threads, **kwargs)

    def stop(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()


# ---------------------------------------------------------------------------------- what is on disk

def tuning_file():
    """The tuning results file as {"path", "machines": {name: [entry, ...]}}."""
    result = {"path": str(TUNING_FILE.relative_to(ROOT)), "machines": {}}
    if not TUNING_FILE.exists():
        return result
    machine = None
    line_re = re.compile(r"^(\S+) (\S+) v(\d+) (.*?) -> (.*?) \| ([\d.]+) ms \(default ([\d.]+) ms\) (\S+)$")

    def pairs(text):
        return [[k, int(v)] for k, v in (item.split("=", 1) for item in text.split())]

    for line in TUNING_FILE.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("machine "):
            machine = line[8:].strip()
            result["machines"].setdefault(machine, [])
            continue
        match = line_re.match(line)
        if machine is None or not match:
            continue
        op, device, version, key, settings, best, default, mode = match.groups()
        result["machines"][machine].append({
            "op": op, "device": device, "version": int(version), "key": key,
            "settings": pairs(settings), "best_ms": float(best), "default_ms": float(default), "mode": mode})
    return result


def program_source(name):
    path = PROGRAMS / f"{name}.cpp"
    if not path.exists():
        return None
    torch_twin = PROGRAMS / "torch" / f"{name}.py"
    return {"file": str(path.relative_to(ROOT)), "first_line": 1, "lines": path.read_text().splitlines(),
            "torch_file": str(torch_twin.relative_to(ROOT)) if torch_twin.exists() else None}


DECLARATION = re.compile(r"^(?:Tensor|std::vector<Tensor>|DropoutResult)\s+(\w+)\(")


def op_docs():
    """Each public op's description: the comment right above its declaration in include/mensurflow/ops.
    Returns {name: {"summary", "text", "signature", "file", "line"}}."""
    docs = {}
    for path in sorted((ROOT / "include" / "mensurflow" / "ops").glob("*.hpp")):
        lines = path.read_text().splitlines()
        for i, line in enumerate(lines):
            match = DECLARATION.match(line)
            if not match:
                continue
            comment = []
            j = i - 1
            while j >= 0 and lines[j].strip().startswith("//"):
                comment.insert(0, lines[j].strip()[2:].strip())
                j -= 1
            declaration = line
            k = i
            while ";" not in lines[k] and k + 1 < len(lines):
                k += 1
                declaration += " " + lines[k].strip()
            signature = re.sub(r"\s+", " ", declaration.split(";")[0])
            signature = re.sub(r",?\s*Execution execution = Execution::Auto", "", signature)
            name = match.group(1)
            if "Prepacked" in signature:
                continue  # the prepacked-weights overload; the dashboard times the plain op
            if name in docs:
                if "int axis" not in signature:
                    continue
                name += "(axis)"
            text = " ".join(comment)
            summary = re.split(r"(?<=\.)\s+(?=[A-Z])", text, maxsplit=1)[0] if text else ""
            docs[name] = {"summary": summary, "text": text, "signature": signature,
                          "file": str(path.relative_to(ROOT)), "line": i + 1}
    return docs


def git_info():
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    commit = git("rev-parse", "--short", "HEAD") or None
    dirty = bool(git("status", "--porcelain", "--untracked-files=no")) if commit else None
    return {"commit": commit, "dirty": dirty}


def machine_info(devices):
    """This computer: CPU, OS, hostname, GPU names, and a fingerprint of the hardware."""
    cpu = platform.processor() or platform.machine()
    gpus = []
    try:
        if sys.platform == "darwin":
            cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                 text=True, timeout=5).stdout.strip() or cpu
            shown = subprocess.run(["system_profiler", "SPDisplaysDataType", "-json"], capture_output=True,
                                   text=True, timeout=20).stdout
            gpus = [d.get("sppci_model") for d in json.loads(shown or "{}").get("SPDisplaysDataType", [])]
        elif sys.platform.startswith("linux"):
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
            listed = subprocess.run(["lspci"], capture_output=True, text=True, timeout=5).stdout
            gpus = [l.split(": ", 1)[1] for l in listed.splitlines() if " VGA " in l or "3D controller" in l]
        elif sys.platform == "win32":
            cpu = platform.processor() or cpu
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    os_name = f"{platform.system()} {platform.release()}"
    info = {"hostname": platform.node().split(".")[0], "os": os_name, "cpu": cpu,
            "devices": {"devices": devices, "gpus": [g for g in gpus if g]}}
    basis = json.dumps([cpu, sorted(info["devices"]["gpus"]), platform.system(), platform.node()])
    info["fingerprint"] = hashlib.sha256(basis.encode()).hexdigest()[:24]
    return info


# ---------------------------------------------------------------------------------- jobs

class Job:
    def __init__(self, kind, request):
        self.id = uuid.uuid4().hex[:12]
        self.kind = kind
        self.request = request
        self.status = "queued"
        self.events = []
        self.cond = threading.Condition()
        self.cancelled = False
        self.created = time.time()

    def emit(self, type_, **data):
        with self.cond:
            event = {"seq": len(self.events), "type": type_, "job": self.id, **data}
            self.events.append(event)
            self.cond.notify_all()

    def summary(self):
        return {"id": self.id, "kind": self.kind, "status": self.status, "events": len(self.events),
                "request": {k: v for k, v in self.request.items() if k != "cells"}}


class Jobs:
    """One worker thread, so measurements never overlap."""

    def __init__(self, app):
        self.app = app
        self.queue = queue.Queue()
        self.jobs = {}
        self.current = None
        self.lock = threading.Lock()
        threading.Thread(target=self.work, daemon=True).start()

    def submit(self, kind, request):
        job = Job(kind, request)
        with self.lock:
            self.jobs[job.id] = job
            # Old finished jobs are forgotten, so the dict does not grow without end.
            done = [j for j in self.jobs.values() if j.status in ("done", "failed", "cancelled")]
            for old in sorted(done, key=lambda j: j.created)[:-50]:
                del self.jobs[old.id]
        job.emit("queued", position=self.queue.qsize())
        self.queue.put(job)
        return job

    def stop(self, job_id=None):
        with self.lock:
            targets = [self.jobs[job_id]] if job_id in self.jobs else list(self.jobs.values()) if job_id is None else []
        for job in targets:
            if job.status in ("queued", "running"):
                job.cancelled = True
        if self.current and self.current.cancelled:
            self.app.runner.stop()

    def active(self):
        with self.lock:
            return [j.summary() for j in self.jobs.values() if j.status in ("queued", "running")]

    def work(self):
        while True:
            job = self.queue.get()
            if job.cancelled:
                job.status = "cancelled"
                job.emit("done", status="cancelled")
                continue
            self.current = job
            job.status = "running"
            job.emit("started")
            try:
                getattr(self.app, "job_" + job.kind)(job)
                job.status = "cancelled" if job.cancelled else "done"
            except Cancelled:
                job.status = "cancelled"
            except Exception as error:  # noqa: BLE001 (reported to the page)
                job.status = "failed"
                job.emit("error", message=f"{type(error).__name__}: {error}")
            self.current = None
            job.emit("done", status=job.status)


# ---------------------------------------------------------------------------------- the app

class App:
    def __init__(self, binary, store, store_note):
        self.runner = Runner(binary)
        self.store = store
        self.store_note = store_note
        self.jobs = Jobs(self)
        self.machine = None
        self.machine_id = None
        self.git = git_info()
        self.torch_info = None
        self.lock = threading.Lock()

    # ---- listing

    def listing(self, refresh=False):
        with self.lock:
            if self.runner.listing is None or refresh or self.runner.listing_stamp != self.runner.stamp():
                self.runner.listing_stamp = self.runner.stamp()
                listing = self.runner.observe(["list"])
                listing["scalar_build"] = self.runner.scalar.exists()
                for op in listing.get("ops", []):
                    op["modes"] = self.op_modes(op, listing)
                    op["sizes_by_label"] = {label: size_for(op, label) for label in SIZE_LABELS}
                for program in listing.get("programs", []):
                    try:
                        program["file"] = str(Path(program["file"]).resolve().relative_to(ROOT))
                    except ValueError:
                        pass
                    program["torch_twin"] = (PROGRAMS / "torch" / f"{program['name']}.py").exists()
                self.runner.listing = listing
                if "fatal" not in listing:
                    self.machine = machine_info(listing.get("devices", []))
                    self.machine_id = None
            listing = dict(self.runner.listing)
        docs = op_docs()  # read fresh, so edited header comments show up on reload
        listing["ops"] = [dict(op, doc=docs.get(op["name"])) for op in listing.get("ops", [])]
        return listing

    def op_modes(self, op, listing):
        """Per mode: "ok", "no kernel" (not implemented), or "no device" (not on this machine)."""
        devices = listing.get("devices", [])
        modes = {}
        for mode, spec in MODES.items():
            device = spec["device"]
            if mode == "cpu_seq" and not listing.get("scalar_build"):
                modes[mode] = "no device"
            elif device not in devices:
                modes[mode] = "no device"
            elif mode == "metal" and op["name"] in MPSGRAPH_OPS or mode == "mps_graph" and op["name"] not in MPSGRAPH_OPS:
                modes[mode] = "no kernel"
            else:
                modes[mode] = "ok" if op["support"].get(device) == "ok" else "no kernel"
        return modes

    def machine_row(self):
        if self.machine_id is None:
            if self.machine is None:
                self.listing()
            self.machine_id = self.store.ensure_machine(self.machine)
        return self.machine_id

    def person_id(self, name):
        if name not in PEOPLE:
            raise ValueError(f"choose who you are first (one of {', '.join(PEOPLE)})")
        return PEOPLE.index(name) + 1

    def find_op(self, name):
        for op in self.listing().get("ops", []):
            if op["name"] == name:
                return op
        raise ValueError(f"unknown op {name}")

    def timing_args(self, settings):
        if settings.get("timing") == "count":
            return ["--repeat", str(max(1, int(settings.get("value") or 100)))]
        return ["--min-time", str(max(0.01, float(settings.get("value") or 1.0)))]

    def torch_status(self):
        if self.torch_info is None:
            try:
                out = subprocess.run([sys.executable, "-c", "import torch, json; print(json.dumps({'version': "
                                      "torch.__version__, 'mps': torch.backends.mps.is_available(), 'cuda': "
                                      "torch.cuda.is_available()}))"], capture_output=True, text=True, timeout=60)
                self.torch_info = json.loads(out.stdout) if out.returncode == 0 else {"error": "not installed"}
            except (OSError, subprocess.SubprocessError, ValueError):
                self.torch_info = {"error": "not installed"}
            if "error" not in self.torch_info:
                listed = self.runner.torch(["list"])
                self.torch_info["ops"] = listed.get("ops", [])
            self.torch_info["python"] = sys.executable
        return self.torch_info

    # ---- jobs

    def job_kernels(self, job):
        """Runs Kernels-table cells: [{op, mode}], each at the size label, stored as measurements."""
        request = job.request
        person = self.person_id(request.get("person"))
        settings = request.get("settings") or {}
        label = settings.get("size_label") or "medium"
        threads = int(settings.get("threads") or 0) or None
        cells = request.get("cells") or []
        machine = self.machine_row()
        self.git = git_info()
        for index, cell in enumerate(cells):
            if job.cancelled:
                raise Cancelled()
            op = self.find_op(cell["op"])
            mode = cell["mode"]
            spec = MODES[mode]
            job.emit("task", index=index, total=len(cells), op=op["name"], mode=mode)
            if op["modes"].get(mode) != "ok":
                job.emit("result", index=index, op=op["name"], mode=mode, error=op["modes"].get(mode))
                continue
            size = size_for(op, label)
            run_threads = spec.get("threads", None) or threads
            args = ["run", "--op", op["name"], "--device", spec["device"], "--sizes", str(size),
                    "--check", "1", *self.timing_args(settings)]
            result = self.runner.observe(args, run_threads, scalar=spec.get("scalar", False),
                                         cancelled=lambda: job.cancelled)
            if "fatal" in result:
                job.emit("result", index=index, op=op["name"], mode=mode, error=result["fatal"])
                continue
            r = (result.get("results") or [{}])[0]
            if r.get("error"):
                job.emit("result", index=index, op=op["name"], mode=mode, error=r["error"])
                continue
            check = r.get("check") or {}
            row = {
                "person_id": person, "machine_id": machine, "kernel": op["name"], "mode": mode,
                "device": spec["device"], "size_label": label, "size": size, "shape": r.get("inputs"),
                "dtype": "f32", "threads": result.get("threads"), "timing": settings.get("timing") or "duration",
                "timing_value": float(settings.get("value") or 1.0), "samples": r.get("calls"),
                "median_ms": r.get("median_ms"), "mean_ms": r.get("mean_ms"), "p10_ms": r.get("p10_ms"),
                "p90_ms": r.get("p90_ms"), "min_ms": r.get("min_ms"), "kernel_ms": r.get("kernel_ms"),
                "gpu_ms": r.get("gpu_ms"), "rate": r.get("rate"), "rate_unit": r.get("rate_unit"),
                "check_ok": check.get("ok"), "max_abs_error": check.get("max_abs_error"),
                "git_commit": self.git["commit"], "git_dirty": self.git["dirty"],
            }
            stored = self.store.insert("measurements", row)
            previous = self.store.previous_measurement(person, machine, op["name"], mode, label, stored["id"])
            row.update(stored, person=request.get("person"), machine=self.machine["hostname"],
                       machine_cpu=self.machine["cpu"], previous_ms=previous and previous.get("median_ms"),
                       samples_ms=r.get("samples_ms"))
            job.emit("result", index=index, op=op["name"], mode=mode, row=row)

    def job_tune(self, job):
        request = job.request
        person = self.person_id(request.get("person"))
        op = self.find_op(request["op"])
        device = request.get("device") or "cpu:0"
        size = int(request.get("size") or size_for(op, request.get("size_label") or "medium"))
        TUNING_FILE.parent.mkdir(exist_ok=True)
        search = request.get("search") if request.get("search") in ("grid", "binary", "exhaustive") else "grid"
        args = ["tune", "--op", op["name"], "--device", device, "--size", str(size),
                "--execution", request.get("execution") or "default", "--file", str(TUNING_FILE),
                "--retune", "1", "--min-time", str(float(request.get("min_time") or 0.05)),
                "--search", search, "--give-up", str(float(request.get("give_up") or 1.3))]
        result = self.runner.observe(args, int(request.get("threads") or 0) or None,
                                     on_progress=lambda p: job.emit("progress", **p),
                                     cancelled=lambda: job.cancelled)
        if "fatal" in result:
            raise RuntimeError(result["fatal"])
        stored = self.store.insert("tune_runs", {
            "person_id": person, "machine_id": self.machine_row(), "kernel": op["name"], "device": device,
            "size": size, "inputs": result.get("inputs"), "search": search, "result": result,
            "default_ms": result.get("default_ms"), "best_ms": result.get("tuned_ms")})
        job.emit("result", tune=dict(result, **stored, person=request.get("person")))

    def job_program(self, job):
        request = job.request
        person = self.person_id(request.get("person"))
        name = request.get("program") or "mlp"
        args = ["program", "--name", name, "--device", request.get("device") or "cpu:0",
                "--execution", request.get("execution") or "default",
                "--iterations", str(int(request.get("iterations") or 3))]
        result = self.runner.observe(args, int(request.get("threads") or 0) or None,
                                     cancelled=lambda: job.cancelled)
        if "fatal" in result:
            raise RuntimeError(result["fatal"])
        events = result.get("traceEvents") or []
        stats = {"check": result.get("check"), "error": result.get("error"), "events": len(events),
                 "execution": result.get("execution"), "metrics": result.get("metrics") or [],
                 "memory_plan": result.get("memory_plan")}
        stored = self.store.insert("program_runs", {
            "person_id": person, "machine_id": self.machine_row(), "program": name,
            "device": result.get("device"), "iterations": result.get("iterations"),
            "total_ms": result.get("total_ms"), "iteration_ms": result.get("iteration_ms"), "stats": stats,
            "trace": compress_trace(events), "git_commit": git_info()["commit"]})
        result.update(stored, person=request.get("person"), source=program_source(name))
        job.emit("result", program=result)

    def job_bench(self, job):
        """Ours against PyTorch: [{kind: kernel, op, ours_device, torch_device} or
        {kind: program, name, ours_device, torch_device}], at the size label and timing settings."""
        request = job.request
        person = self.person_id(request.get("person"))
        settings = request.get("settings") or {}
        label = settings.get("size_label") or "medium"
        # Both libraries get the same thread count: the setting, or every hardware thread (what
        # OpenMP uses by default; PyTorch would otherwise pick its own number).
        threads = int(settings.get("threads") or 0) or self.listing().get("hardware_threads") or None
        machine = self.machine_row()
        commit = git_info()["commit"]
        items = request.get("items") or []
        for index, item in enumerate(items):
            if job.cancelled:
                raise Cancelled()
            job.emit("task", index=index, total=len(items), item=item)
            ours_device, torch_device = item["ours_device"], item["torch_device"]
            if item["kind"] == "kernel":
                op = self.find_op(item["op"])
                size = size_for(op, label)
                ours = self.runner.observe(["run", "--op", op["name"], "--device", ours_device, "--sizes", str(size),
                                            "--kernel-calls", "20", *self.timing_args(settings)], threads,
                                           cancelled=lambda: job.cancelled)
                theirs = self.runner.torch(["kernel", "--op", op["name"], "--size", str(size), "--device", torch_device,
                                            "--timing", settings.get("timing") or "duration",
                                            "--value", str(settings.get("value") or 1.0)], threads,
                                           cancelled=lambda: job.cancelled)
                r = (ours.get("results") or [{}])[0] if "fatal" not in ours else {"error": ours["fatal"]}
                error = r.get("error") or theirs.get("fatal") or theirs.get("error")
                ours_kernel = r.get("gpu_ms") if r.get("gpu_ms") is not None else (
                    r.get("op_ms") if ours_device.startswith("cpu") else r.get("kernel_ms"))
                row = {"person_id": person, "machine_id": machine, "kind": "kernel", "name": op["name"],
                       "size": size, "shape": r.get("inputs"), "ours_device": ours_device,
                       "torch_device": torch_device, "torch_version": theirs.get("torch_version"),
                       "ours_kernel_ms": ours_kernel, "ours_wall_ms": r.get("median_ms"),
                       "torch_kernel_ms": theirs.get("kernel_ms"), "torch_wall_ms": theirs.get("wall_ms"),
                       "git_commit": commit}
            else:
                name = item["name"]
                iterations = int(item.get("iterations") or 10)
                ours = self.runner.observe(["program", "--name", name, "--device", ours_device, "--trace", "0",
                                            "--iterations", str(iterations)], threads,
                                           cancelled=lambda: job.cancelled)
                theirs = self.runner.torch(["program", "--name", name, "--device", torch_device,
                                            "--iterations", str(iterations)], threads,
                                           cancelled=lambda: job.cancelled)
                error = ours.get("fatal") or ours.get("error") or theirs.get("fatal") or theirs.get("error")
                row = {"person_id": person, "machine_id": machine, "kind": "program", "name": name,
                       "size": iterations, "ours_device": ours_device, "torch_device": torch_device,
                       "torch_version": theirs.get("torch_version"), "ours_wall_ms": ours.get("iteration_ms"),
                       "torch_wall_ms": theirs.get("iteration_ms"), "git_commit": commit}
            if error:
                job.emit("result", index=index, item=item, error=str(error)[:600], partial=row)
                continue
            row.update(self.store.insert("benchmarks", row), person=request.get("person"),
                       machine=self.machine["hostname"])
            job.emit("result", index=index, item=item, row=row)


# ---------------------------------------------------------------------------------- HTTP

STATIC_TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
                ".js": "text/javascript; charset=utf-8", ".svg": "image/svg+xml", ".json": "application/json"}


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            if "/events" not in (args[0] if args else ""):
                sys.stderr.write("  " + fmt % args + "\n")

        def send(self, status, body, content_type="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body, default=str).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def body(self):
            length = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(length) or b"{}")

        def static(self, path):
            rel = "index.html" if path in ("", "/") else path.lstrip("/")
            target = (WEB / rel).resolve()
            if WEB not in target.parents and target != WEB / "index.html" or not target.is_file():
                return self.send(404, {"fatal": "not found"})
            self.send(200, target.read_bytes(), STATIC_TYPES.get(target.suffix, "application/octet-stream"))

        def events(self, job_id):
            job = app.jobs.jobs.get(job_id)
            if job is None:
                return self.send(404, {"fatal": "no such job"})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            sent = 0
            try:
                while True:
                    with job.cond:
                        while sent >= len(job.events):
                            if not job.cond.wait(timeout=15):
                                break
                        pending = job.events[sent:]
                    if not pending:
                        self.wfile.write(b": keep-alive\n\n")
                        self.wfile.flush()
                        continue
                    for event in pending:
                        self.wfile.write(f"data: {json.dumps(event, default=str)}\n\n".encode())
                        sent += 1
                    self.wfile.flush()
                    if pending[-1]["type"] == "done":
                        return
            except (BrokenPipeError, ConnectionResetError):
                return

        def do_GET(self):
            url = urlparse(self.path)
            path, query = url.path, parse_qs(url.query)
            arg = lambda key, default=None: query.get(key, [default])[0]  # noqa: E731
            try:
                if not path.startswith("/api/"):
                    return self.static(path)
                if path == "/api/config":
                    listing = app.listing()
                    return self.send(200, {
                        "people": PEOPLE, "default_person": os.environ.get("MENSURFLOW_USER"),
                        "store": app.store.kind, "store_note": app.store_note, "store_ready": app.store.ready(),
                        "machine": app.machine, "git": app.git, "modes": {k: v["label"] for k, v in MODES.items()},
                        "size_labels": SIZE_LABELS, "fatal": listing.get("fatal")})
                if path == "/api/list":
                    return self.send(200, app.listing(refresh=arg("refresh") == "1"))
                if path == "/api/measurements":
                    return self.send(200, app.store.latest_measurements(arg("size", "medium")))
                match = re.match(r"^/api/kernel/(.+)/(history|tunes)$", path)
                if match:
                    name = unquote(match.group(1))
                    rows = app.store.measurements(name) if match.group(2) == "history" else app.store.tune_runs(name)
                    return self.send(200, rows)
                if path == "/api/space":
                    op = app.find_op(arg("op"))
                    size = arg("size") or size_for(op, arg("size_label", "medium"))
                    return self.send(200, app.runner.observe(["space", "--op", op["name"], "--device",
                                                              arg("device", "cpu:0"), "--size", str(size)]))
                if path == "/api/programs/runs":
                    return self.send(200, app.store.program_runs(arg("program")))
                match = re.match(r"^/api/programs/runs/(\d+)/trace$", path)
                if match:
                    return self.send(200, {"traceEvents": app.store.program_trace(int(match.group(1)))})
                if path == "/api/programs/source":
                    return self.send(200, program_source(arg("name", "mlp")) or {"fatal": "no such program"})
                if path == "/api/benchmarks":
                    return self.send(200, app.store.benchmarks())
                if path == "/api/torch":
                    return self.send(200, app.torch_status())
                if path == "/api/tuning":
                    return self.send(200, tuning_file())
                if path == "/api/jobs":
                    return self.send(200, app.jobs.active())
                match = re.match(r"^/api/jobs/(\w+)/events$", path)
                if match:
                    return self.events(match.group(1))
                return self.send(404, {"fatal": "not found"})
            except Exception as error:  # noqa: BLE001
                return self.send(500, {"fatal": f"{type(error).__name__}: {error}"})

        def do_POST(self):
            path = urlparse(self.path).path
            try:
                request = self.body()
                if path == "/api/jobs":
                    kind = request.get("kind")
                    if kind not in ("kernels", "tune", "program", "bench"):
                        return self.send(400, {"fatal": f"unknown job kind {kind}"})
                    app.person_id(request.get("person"))  # fail now, not in the queue
                    return self.send(200, app.jobs.submit(kind, request).summary())
                if path == "/api/jobs/stop":
                    app.jobs.stop(request.get("job"))
                    return self.send(200, {"ok": True})
                return self.send(404, {"fatal": "not found"})
            except ValueError as error:
                return self.send(400, {"fatal": str(error)})
            except Exception as error:  # noqa: BLE001
                return self.send(500, {"fatal": f"{type(error).__name__}: {error}"})

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bin", help="path to the observe binary")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--migrate", action="store_true", help="create or update the database tables and exit")
    parser.add_argument("--local", action="store_true", help="use the local SQLite file even if DATABASE_URL is set")
    options = parser.parse_args()

    env = dict(load_env(ROOT / ".env"))
    env.update({k: v for k, v in os.environ.items() if k.startswith("DATABASE_URL")})
    if options.local:
        env.pop("DATABASE_URL", None)
    store, note = open_store(env, LOCAL_DB)
    if options.migrate:
        if store.kind != "neon":
            sys.exit(f"not migrating: {note}")
        applied = store.migrate()
        print("applied: " + (", ".join(applied) if applied else "nothing (up to date)"))
        return
    print(f"results: {'Neon Postgres' if store.kind == 'neon' else 'local file ' + str(LOCAL_DB)}"
          + (f" ({note})" if note else ""))
    if store.kind == "neon" and not store.ready():
        print("the database has no tables yet: run serve.py --migrate")
    app = App(find_binary(options.bin), store, note)
    server = ThreadingHTTPServer(("127.0.0.1", options.port), make_handler(app))
    server.daemon_threads = True
    print(f"observe binary: {app.runner.binary}")
    print(f"dashboard: http://localhost:{options.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
