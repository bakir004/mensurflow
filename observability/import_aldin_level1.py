"""Import the archived December 20 observe JSON. Default mode only reads Neon."""
import argparse
import json
from pathlib import Path

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from store import load_env

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "docs/benchmarks/raw/aldin-level1-2026-12-20"
SOURCE = ARCHIVE.name
SIZES = {16384: "small", 1048576: "medium", 16777216: "large"}
URL = load_env(ROOT / ".env")["DATABASE_URL"]


def measurements():
    rows = {}
    for op in ("dot", "scal", "asum", "nrm2", "copy"):
        for backend, mode in (("cpu", "cpu_threaded"), ("vulkan", "vulkan")):
            path = ARCHIVE / f"observe-{op}-{backend}.json"
            run = json.loads(path.read_text())
            if (run["op"], run["device"], run["threads"]) != (op, backend + ":0", 12):
                raise ValueError(path.name)
            for r in run["results"]:
                check = r.get("check") or {}
                if r["calls"] != 9 or (backend == "vulkan" and check.get("ok") is not True):
                    raise ValueError(f"Failed validation in {path.name}")
                key = (op, mode, r["size"])
                if key in rows:
                    raise ValueError(f"Duplicate {key}")
                rows[key] = dict(
                    kernel=op, mode=mode, device=run["device"], size=r["size"],
                    size_label=SIZES[r["size"]], shape=r["inputs"], dtype="f32",
                    threads=12, timing="count", timing_value=9, samples=r["calls"],
                    check_ok=check.get("ok"), max_abs_error=check.get("max_abs_error"),
                    git_commit="4084c26", git_dirty=True,
                    settings={"archive": SOURCE, "file": path.name, "run_date": "2026-12-20"},
                    **{k: r.get(k) for k in ("median_ms", "mean_ms", "min_ms", "p10_ms",
                                             "p90_ms", "gpu_ms", "kernel_ms", "rate", "rate_unit")})
    if len(rows) != 30:
        raise ValueError("Expected 30 measurements")
    return rows


def readback(db, expected):
    found = {}
    for row in db.execute("""
        SELECT m.* FROM measurements m JOIN people p ON p.id=m.person_id
        JOIN machines h ON h.id=m.machine_id
        WHERE p.name='Aldin' AND h.fingerprint=%s AND m.settings->>'archive'=%s
    """, (SOURCE, SOURCE)):
        key = (row["kernel"], row["mode"], row["size"])
        if key in found or key not in expected or any(row[k] != v for k, v in expected[key].items()):
            raise ValueError(f"Duplicate or mismatched row {key}")
        found[key] = row["id"]
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--upload", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    expected = measurements()
    meta = json.loads((ARCHIVE / "metadata.json").read_text())
    hw = meta["machine"]
    if meta["person"] != "Aldin" or not meta["revision"].startswith("4084c26 "):
        raise ValueError("Unexpected archive metadata")
    with psycopg.connect(URL, row_factory=dict_row) as db:
        if args.upload:
            db.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (SOURCE,))
        else:
            db.execute("SET TRANSACTION READ ONLY")
        existing = readback(db, expected)
        print(f"Validated {len(expected)} archived rows. {len(existing)} matched in Neon.")
        if args.upload:
            # The original hostname is unknown. Keep an archive-specific machine identity.
            db.execute("""INSERT INTO machines(fingerprint,hostname,os,cpu,devices)
                          VALUES (%s,%s,%s,%s,%s) ON CONFLICT (fingerprint) DO NOTHING""",
                       (SOURCE, "Ryzen 5 7430U (archive)", hw["os"], hw["cpu"],
                        Jsonb({"devices": ["cpu:0", "vulkan:0"], "gpus": [hw["gpu"]]})))
            machine = db.execute("SELECT id FROM machines WHERE fingerprint=%s AND cpu=%s",
                                 (SOURCE, hw["cpu"])).fetchone()["id"]
            person = db.execute("SELECT id FROM people WHERE name='Aldin'").fetchone()["id"]
            for key, data in expected.items():
                if key in existing:
                    continue
                row = dict(data, person_id=person, machine_id=machine)
                values = [Jsonb(v) if isinstance(v, (dict, list)) else v for v in row.values()]
                db.execute(f"INSERT INTO measurements ({','.join(row)}) VALUES ({','.join(['%s']*len(row))})",
                           values)
            if len(readback(db, expected)) != len(expected):
                raise ValueError("Incomplete import, rolling back")
    if args.upload or args.verify:
        with psycopg.connect(URL, row_factory=dict_row) as db:
            db.execute("SET TRANSACTION READ ONLY")
            matched = readback(db, expected)
            if len(matched) != len(expected):
                raise SystemExit(f"Verification failed, found {len(matched)}/30")
            for key, row_id in sorted(matched.items()):
                print(row_id, *key)
            print("Verified 30/30 measurements on a separate Neon connection.")


if __name__ == "__main__":
    main()
