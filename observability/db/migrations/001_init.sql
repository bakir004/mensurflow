-- Shared results of the observability dashboard (Neon Postgres). Applied by `serve.py --migrate`.
-- Times are milliseconds per call (double precision). One measurement row is one kernel, run one
-- way (mode), by one person on one machine, at one size.

create table if not exists people (
  id   smallint primary key,
  name text unique not null
);
insert into people (id, name) values (1, 'Aldin'), (2, 'Asja'), (3, 'Bakir'), (4, 'Tarik'), (5, 'Vedad')
on conflict do nothing;

-- A computer, identified by a hash of its CPU, GPUs and OS, so the same person's laptop and
-- desktop are told apart.
create table if not exists machines (
  id          serial primary key,
  fingerprint text unique not null,
  hostname    text,
  os          text,
  cpu         text,
  devices     jsonb,
  created_at  timestamptz not null default now()
);

-- mode: cpu_seq | cpu_simd | cpu_threaded | metal | mps_graph | cuda | vulkan
create table if not exists measurements (
  id            bigserial primary key,
  person_id     smallint not null references people,
  machine_id    int not null references machines,
  kernel        text not null,
  mode          text not null,
  device        text not null,            -- cpu:0, metal:0, ...
  size_label    text not null,            -- small | medium | large | custom
  size          bigint not null,          -- the runner's size (elements or matrix side)
  shape         jsonb not null,           -- input shapes
  dtype         text not null default 'f32',
  threads       int,
  timing        text not null check (timing in ('duration', 'count')),
  timing_value  double precision not null, -- seconds, or number of calls
  samples       bigint not null,
  median_ms     double precision not null,
  mean_ms       double precision,
  p10_ms        double precision,
  p90_ms        double precision,
  min_ms        double precision,
  kernel_ms     double precision,         -- median of the `kernel` spans (tracing builds)
  gpu_ms        double precision,         -- median of the GPU timestamps (Vulkan)
  rate          double precision,
  rate_unit     text,
  check_ok      boolean,                  -- GPU result against the CPU, when checked
  max_abs_error double precision,
  settings      jsonb,
  git_commit    text,
  git_dirty     boolean,
  created_at    timestamptz not null default now()
);
create index if not exists measurements_lookup
  on measurements (kernel, mode, size_label, person_id, created_at desc);

-- The newest row per person, machine, kernel, mode and size: what the tables show.
create or replace view latest_measurements as
  select distinct on (person_id, machine_id, kernel, mode, size_label) *
  from measurements
  order by person_id, machine_id, kernel, mode, size_label, created_at desc;

create table if not exists program_runs (
  id           bigserial primary key,
  person_id    smallint not null references people,
  machine_id   int not null references machines,
  program      text not null,
  device       text not null,
  iterations   int not null,
  total_ms     double precision,
  iteration_ms double precision,
  stats        jsonb,                     -- check, error, event count
  trace        bytea,                     -- gzip of the Chrome trace JSON
  git_commit   text,
  created_at   timestamptz not null default now()
);
create index if not exists program_runs_lookup on program_runs (program, created_at desc);

-- Ours against PyTorch, for one kernel or one whole program.
create table if not exists benchmarks (
  id              bigserial primary key,
  person_id       smallint not null references people,
  machine_id      int not null references machines,
  kind            text not null check (kind in ('kernel', 'program')),
  name            text not null,
  size            bigint,
  shape           jsonb,
  ours_device     text not null,
  torch_device    text not null,
  torch_version   text,
  ours_kernel_ms  double precision,
  ours_wall_ms    double precision,
  torch_kernel_ms double precision,
  torch_wall_ms   double precision,
  git_commit      text,
  created_at      timestamptz not null default now()
);
create index if not exists benchmarks_lookup on benchmarks (kind, name, created_at desc);

create table if not exists tune_runs (
  id          bigserial primary key,
  person_id   smallint not null references people,
  machine_id  int not null references machines,
  kernel      text not null,
  device      text not null,
  size        bigint,
  inputs      jsonb,
  search      text,
  result      jsonb not null,             -- the runner's full tune report
  default_ms  double precision,
  best_ms     double precision,
  created_at  timestamptz not null default now()
);
create index if not exists tune_runs_lookup on tune_runs (kernel, device, created_at desc);
