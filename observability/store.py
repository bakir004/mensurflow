"""Where the dashboard keeps results: the team's shared Neon Postgres database, or a local SQLite file.

The Postgres store is used when DATABASE_URL is set (serve.py reads the repository's .env) and the
psycopg driver is installed (observability/requirements.txt). Otherwise results go to
observability/results/local.db, which only this computer sees.

Both stores have the same methods and return plain dicts. Times are milliseconds per call.
"""

import gzip
import json
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
MIGRATIONS = HERE / "db" / "migrations"
PEOPLE = ["Aldin", "Asja", "Bakir", "Tarik", "Vedad"]

# Columns of each table that callers may set (the rest have defaults). jsonb columns are marked so
# both stores encode them.
COLUMNS = {
    "measurements": ["person_id", "machine_id", "kernel", "mode", "device", "size_label", "size",
                     "shape:json", "dtype", "threads", "timing", "timing_value", "samples",
                     "median_ms", "mean_ms", "p10_ms", "p90_ms", "min_ms", "kernel_ms", "gpu_ms",
                     "rate", "rate_unit", "check_ok", "max_abs_error", "settings:json", "git_commit",
                     "git_dirty"],
    "program_runs": ["person_id", "machine_id", "program", "device", "iterations", "total_ms",
                     "iteration_ms", "stats:json", "trace:bytes", "git_commit"],
    "benchmarks": ["person_id", "machine_id", "kind", "name", "size", "shape:json", "ours_device",
                   "torch_device", "torch_version", "ours_kernel_ms", "ours_wall_ms",
                   "torch_kernel_ms", "torch_wall_ms", "git_commit"],
    "tune_runs": ["person_id", "machine_id", "kernel", "device", "size", "inputs:json", "search",
                  "result:json", "default_ms", "best_ms"],
}


def load_env(path):
    """KEY=VALUE lines of a .env file into a dict (quotes stripped; comments and blanks skipped)."""
    values = {}
    if not path.exists():
        return values
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[7:].strip()
        values[key] = value.strip().strip("'\"")
    return values


def compress_trace(events):
    return gzip.compress(json.dumps(events).encode())


def decompress_trace(blob):
    return json.loads(gzip.decompress(bytes(blob))) if blob else []


def iso(value):
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, timezone.utc).isoformat()
    return value


def split_columns(table):
    names, kinds = [], {}
    for column in COLUMNS[table]:
        name, _, kind = column.partition(":")
        names.append(name)
        kinds[name] = kind
    return names, kinds


class PostgresStore:
    kind = "neon"

    def __init__(self, url, direct_url=None):
        import psycopg  # noqa: F401 (checked here so a missing driver falls back to SQLite)
        from psycopg.rows import dict_row
        self.url = url
        self.direct_url = direct_url or url
        self.dict_row = dict_row
        self.lock = threading.Lock()
        self.conn = None
        self.connect()

    def connect(self):
        import psycopg
        self.conn = psycopg.connect(self.url, autocommit=True, row_factory=self.dict_row,
                                    connect_timeout=15)

    def query(self, sql, params=(), fetch=True):
        import psycopg
        with self.lock:
            for attempt in range(2):
                try:
                    if self.conn is None or self.conn.closed:
                        self.connect()
                    with self.conn.cursor() as cur:
                        cur.execute(sql, params)
                        return cur.fetchall() if fetch and cur.description else None
                except psycopg.OperationalError:
                    # Neon suspends idle computes and the pooler drops idle connections: reconnect once.
                    self.conn = None
                    if attempt:
                        raise

    def migrate(self):
        """Applies db/migrations/NNN_*.sql in order, each once, over the direct (unpooled) connection."""
        import psycopg
        applied = []
        with psycopg.connect(self.direct_url, autocommit=True) as conn:
            conn.execute("create table if not exists schema_migrations "
                         "(version int primary key, applied_at timestamptz not null default now())")
            done = {row[0] for row in conn.execute("select version from schema_migrations")}
            for path in sorted(MIGRATIONS.glob("*.sql")):
                version = int(path.name.split("_", 1)[0])
                if version in done:
                    continue
                with conn.transaction():
                    conn.execute(path.read_text())
                    conn.execute("insert into schema_migrations (version) values (%s)", (version,))
                applied.append(path.name)
        return applied

    def ready(self):
        rows = self.query("select to_regclass('public.measurements') is not null as ok")
        return bool(rows and rows[0]["ok"])

    def people(self):
        return self.query("select id, name from people order by id")

    def ensure_machine(self, info):
        rows = self.query(
            "insert into machines (fingerprint, hostname, os, cpu, devices) values (%s, %s, %s, %s, %s) "
            "on conflict (fingerprint) do update set hostname = excluded.hostname returning id",
            (info["fingerprint"], info["hostname"], info["os"], info["cpu"], json.dumps(info["devices"])))
        return rows[0]["id"]

    def insert(self, table, row):
        names, kinds = split_columns(table)
        present = [n for n in names if n in row]
        values = []
        for n in present:
            v = row[n]
            if kinds[n] == "json" and v is not None:
                v = json.dumps(v)
            values.append(v)
        placeholders = ", ".join("%s::jsonb" if kinds[n] == "json" else "%s" for n in present)
        rows = self.query(f"insert into {table} ({', '.join(present)}) values ({placeholders}) "
                          f"returning id, created_at", values)
        return {"id": rows[0]["id"], "created_at": iso(rows[0]["created_at"])}

    def _rows(self, sql, params=()):
        out = []
        for row in self.query(sql, params) or []:
            row = dict(row)
            if "created_at" in row:
                row["created_at"] = iso(row["created_at"])
            out.append(row)
        return out

    MACHINE = "m.hostname as machine, m.cpu as machine_cpu, m.devices as machine_devices"

    def latest_measurements(self, size_label):
        return self._rows(
            f"select l.*, p.name as person, {self.MACHINE}, "
            "(select x.median_ms from measurements x where x.kernel = l.kernel and x.mode = l.mode "
            " and x.size_label = l.size_label and x.person_id = l.person_id and x.machine_id = l.machine_id "
            " and x.id < l.id order by x.created_at desc limit 1) as previous_ms "
            "from latest_measurements l "
            "join people p on p.id = l.person_id join machines m on m.id = l.machine_id "
            "where l.size_label = %s", (size_label,))

    def measurements(self, kernel, limit=2000):
        return self._rows(
            f"select x.*, p.name as person, {self.MACHINE} from measurements x "
            "join people p on p.id = x.person_id join machines m on m.id = x.machine_id "
            "where x.kernel = %s order by x.created_at desc limit %s", (kernel, limit))

    def previous_measurement(self, person_id, machine_id, kernel, mode, size_label, before_id):
        rows = self._rows(
            "select median_ms from measurements where person_id = %s and machine_id = %s and kernel = %s "
            "and mode = %s and size_label = %s and id < %s order by id desc limit 1",
            (person_id, machine_id, kernel, mode, size_label, before_id))
        return rows[0] if rows else None

    def program_runs(self, program=None, limit=50):
        where, params = ("where r.program = %s", (program, limit)) if program else ("", (limit,))
        return self._rows(
            "select r.id, r.program, r.device, r.iterations, r.total_ms, r.iteration_ms, r.stats, "
            f"r.git_commit, r.created_at, p.name as person, {self.MACHINE} from program_runs r "
            "join people p on p.id = r.person_id join machines m on m.id = r.machine_id "
            f"{where} order by r.created_at desc limit %s", params)

    def program_trace(self, run_id):
        rows = self.query("select trace from program_runs where id = %s", (run_id,))
        return decompress_trace(rows[0]["trace"]) if rows else None

    def benchmarks(self, limit=1000):
        return self._rows(
            f"select distinct on (b.person_id, b.machine_id, b.kind, b.name, b.size, b.ours_device, "
            f"b.torch_device) b.*, p.name as person, {self.MACHINE} from benchmarks b "
            "join people p on p.id = b.person_id join machines m on m.id = b.machine_id "
            "order by b.person_id, b.machine_id, b.kind, b.name, b.size, b.ours_device, b.torch_device, "
            "b.created_at desc limit %s", (limit,))

    def tune_runs(self, kernel, limit=30):
        return self._rows(
            f"select t.*, p.name as person, {self.MACHINE} from tune_runs t "
            "join people p on p.id = t.person_id join machines m on m.id = t.machine_id "
            "where t.kernel = %s order by t.created_at desc limit %s", (kernel, limit))


class SqliteStore:
    """The same tables in a local file: one row per record, the record itself as JSON. Queries load
    the table and filter in Python, which is fine for one person's results."""

    kind = "local"

    def __init__(self, path):
        path.parent.mkdir(exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.lock = threading.Lock()
        with self.lock:
            self.db.execute("create table if not exists records (id integer primary key, tbl text, "
                            "created_at real, data text, trace blob)")
            self.db.execute("create table if not exists machines (id integer primary key, "
                            "fingerprint text unique, data text)")
            self.db.commit()

    def migrate(self):
        return []

    def ready(self):
        return True

    def people(self):
        return [{"id": i + 1, "name": n} for i, n in enumerate(PEOPLE)]

    def ensure_machine(self, info):
        with self.lock:
            row = self.db.execute("select id from machines where fingerprint = ?", (info["fingerprint"],)).fetchone()
            if row:
                return row[0]
            cur = self.db.execute("insert into machines (fingerprint, data) values (?, ?)",
                                  (info["fingerprint"], json.dumps(info)))
            self.db.commit()
            return cur.lastrowid

    def insert(self, table, row):
        names, kinds = split_columns(table)
        data = {n: row.get(n) for n in names if kinds[n] != "bytes"}
        trace = row.get("trace") if "trace" in names else None
        now = time.time()
        with self.lock:
            cur = self.db.execute("insert into records (tbl, created_at, data, trace) values (?, ?, ?, ?)",
                                  (table, now, json.dumps(data), trace))
            self.db.commit()
        return {"id": cur.lastrowid, "created_at": iso(now)}

    def _all(self, table):
        with self.lock:
            rows = self.db.execute("select id, created_at, data from records where tbl = ? order by id",
                                   (table,)).fetchall()
            machines = {mid: json.loads(data) for mid, data in self.db.execute("select id, data from machines")}
        people = {p["id"]: p["name"] for p in self.people()}
        out = []
        for rid, created, data in rows:
            row = json.loads(data)
            row["id"] = rid
            row["created_at"] = iso(created)
            row["person"] = people.get(row.get("person_id"))
            machine = machines.get(row.get("machine_id"), {})
            row["machine"] = machine.get("hostname")
            row["machine_cpu"] = machine.get("cpu")
            row["machine_devices"] = machine.get("devices")
            out.append(row)
        return out

    def latest_measurements(self, size_label):
        latest = {}
        for row in self._all("measurements"):
            if row["size_label"] == size_label:
                key = (row["person_id"], row["machine_id"], row["kernel"], row["mode"])
                row["previous_ms"] = latest[key]["median_ms"] if key in latest else None
                latest[key] = row
        return list(latest.values())

    def measurements(self, kernel, limit=2000):
        return [r for r in reversed(self._all("measurements")) if r["kernel"] == kernel][:limit]

    def previous_measurement(self, person_id, machine_id, kernel, mode, size_label, before_id):
        for r in reversed(self._all("measurements")):
            if (r["id"] < before_id and r["person_id"] == person_id and r["machine_id"] == machine_id
                    and r["kernel"] == kernel and r["mode"] == mode and r["size_label"] == size_label):
                return r
        return None

    def program_runs(self, program=None, limit=50):
        rows = [r for r in reversed(self._all("program_runs")) if not program or r["program"] == program]
        return rows[:limit]

    def program_trace(self, run_id):
        with self.lock:
            row = self.db.execute("select trace from records where id = ? and tbl = 'program_runs'",
                                  (run_id,)).fetchone()
        return decompress_trace(row[0]) if row else None

    def benchmarks(self, limit=1000):
        latest = {}
        for r in self._all("benchmarks"):
            latest[(r["person_id"], r["machine_id"], r["kind"], r["name"], r.get("size"),
                    r["ours_device"], r["torch_device"])] = r
        return list(latest.values())[:limit]

    def tune_runs(self, kernel, limit=30):
        return [r for r in reversed(self._all("tune_runs")) if r["kernel"] == kernel][:limit]


def open_store(env, local_path):
    """The Neon store when DATABASE_URL is set and psycopg is installed, else the local file.
    Returns (store, note), where note says why the local file is used."""
    url = env.get("DATABASE_URL")
    if url:
        try:
            return PostgresStore(url, env.get("DATABASE_URL_UNPOOLED")), None
        except ImportError:
            note = "psycopg is not installed (pip install -r observability/requirements.txt)"
        except Exception as error:  # noqa: BLE001 (any connection failure: fall back, say why)
            note = f"could not connect to the database: {type(error).__name__}"
    else:
        note = "DATABASE_URL is not set (.env)"
    return SqliteStore(local_path), note
