---
type: operations
title: "Operations: build, install, run, and security"
description: "How to build the gpujoind daemon, CUDA harness, and gpu_spatial extension, configure and run the system (GUCs, systemd, dev script), and how the security model works (read-only role, shared token, socket vs TCP)."
tags: [operations, build, deployment, security, gpujoind, postgres]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-06T13:53:57.766Z
sources:
  - id: openwiki-source-274b73d2eecc3b7e764b27b6
    resource: repo://daemon/gpujoind.cu
  - id: openwiki-source-52b5ba8994af4122b4eb511d
    resource: repo://daemon/loader.h
  - id: openwiki-source-17981ac565a98058a2afc6b5
    resource: repo://daemon/protocol.h
  - id: openwiki-source-b2a076761bd5baac885e314f
    resource: repo://docs/technical-details.md
  - id: openwiki-source-b390409830f52206d24dd435
    resource: repo://ext/gpu_spatial--0.1.sql
  - id: openwiki-source-6566a1dfda99e02b9d01d4ba
    resource: repo://ext/gpu_spatial.c
  - id: openwiki-source-f0d0ee6cc357d8cf7d6f9624
    resource: repo://ext/gpu_spatial.control
  - id: openwiki-source-f8ac2be6f8c34986088be995
    resource: repo://ext/Makefile
  - id: openwiki-source-012f2c78e3b1446dfc35803f
    resource: repo://Makefile
  - id: openwiki-source-23775c3de52f3ab95a13cb8b
    resource: repo://README.md
  - id: openwiki-source-925b7a110ff35690ed435774
    resource: repo://scripts/build_daemon.sh
  - id: openwiki-source-5205b5a4bd17ae9360176e0e
    resource: repo://scripts/build_engine.sh
  - id: openwiki-source-60eed71b285ccac4c5959fb2
    resource: repo://scripts/build_env.sh
  - id: openwiki-source-70c2b0f5bbcc4418872d97b0
    resource: repo://scripts/dev_daemon.sh
  - id: openwiki-source-6d4440457871230e6ad6ce4f
    resource: repo://scripts/setup_cuda.sh
generated: { by: "openwiki/0.9.0", at: "2026-12-06T13:53:57.766Z" }
---

# Operations: build, install, run, and security

This page covers taking postgis-cuda from source to a running deployment: what gets built and how, how the
daemon and extension are configured at runtime, the operational constraints that shape capacity planning, and
the security boundaries. Component internals live on the architecture pages: the [gpujoind daemon](../architecture/gpujoind-daemon.md),
the [Postgres extension](../architecture/postgres-extension.md), and the [wire protocol](../architecture/wire-protocol.md).

## What gets built

The repository produces three binaries, built by separate paths:

| Artifact | Builder | Language / toolchain | Links |
| --- | --- | --- | --- |
| `build/gpujoind` (daemon) | `scripts/build_daemon.sh` | CUDA C++ via `nvcc` | `libpq` (`-lpq`), OpenMP (`-lgomp`) |
| `build/harness` (test/benchmark driver, optional) | `scripts/build_engine.sh` | CUDA C++ via `nvcc` | `-lgomp` |
| `gpu_spatial.so` (Postgres extension) | `ext/Makefile` (PGXS) | plain C, no CUDA | none beyond Postgres server headers |
| `build/gsp_cat` (raw protocol client, optional) | one `cc -O2` line | C | libc only |

The top-level `Makefile` only forwards `all install installcheck uninstall clean` to `ext/` — that is what
`PGXS make install` runs; the daemon is deliberately built separately.

### Toolchain selection (`scripts/build_env.sh`)

Both CUDA build scripts source `scripts/build_env.sh`, which resolves overridable environment variables:

- `NVCC` — defaults to `toolchain/cuda/bin/nvcc` if `scripts/setup_cuda.sh` made one, else `nvcc` on `PATH`,
  else `/usr/local/cuda/bin/nvcc`; errors out with a pointer to `setup_cuda.sh` if none is found.
- `CCBIN` — host compiler for `nvcc`; defaults to `g++-13` when installed, else nvcc's default.
- `ARCH` — GPU architecture, default `sm_90a` (Hopper). The code needs compute capability 8.0+ for warp
  reductions; Ampere (`ARCH=sm_80`) compiles but is untested.

Flags are fixed at `-std=c++17 -O3 -lineinfo -arch=$ARCH --expt-relaxed-constexpr -Xcompiler -fopenmp`
(plus `-ccbin $CCBIN` when set), and the script creates `build/`.

### The glibc ≥ 2.41 + CUDA ≤ 12.9 workaround (`scripts/setup_cuda.sh`)

System nvcc 12.4 and stock CUDA 12.9 headers do not compile against glibc ≥ 2.41: glibc declares
`cospi`/`sinpi`/`rsqrt` `noexcept` and CUDA ≤ 12.9's `math_functions.h` does not, so nvcc fails on every
file. `scripts/setup_cuda.sh` copies `bin`, `nvvm`, and headers into a private `toolchain/cuda` tree
(symlinking `lib`/`lib64` back to the system install) and `sed`-patches `noexcept(true)` onto the six
offending declarations. It needs no root, and the build scripts pick up `toolchain/cuda/bin/nvcc`
automatically once it exists.

### Daemon and harness

`scripts/build_daemon.sh` compiles `daemon/gpujoind.cu` to `${OUT:-build/gpujoind}`. It locates libpq
through `PG_CONFIG` (`pg_config` on `PATH`, else falling back to `/usr/include/postgresql` and
`/usr/lib/x86_64-linux-gnu`), with `PQ_INC`/`PQ_LIB` overridable, and links `-lpq -lgomp`.
`scripts/build_engine.sh` compiles `engine/harness.cu` (the file-based test/benchmark driver) to
`${OUT:-build/harness}` with the same `nvcc` flags plus `-lgomp`. The optional protocol client is a single
command: `cc -O2 -o build/gsp_cat tools/gsp_cat.c`; it takes the token from the `GSP_TOKEN` environment
variable.

### Extension

`ext/Makefile` is a plain PGXS module: `PG_CPPFLAGS = -I$(srcdir)/../daemon` (so the extension compiles
against the shared `daemon/protocol.h` wire format) and `PG_CONFIG ?= pg_config` to locate PGXS. Build it
against the exact server it will run in:

```sh
make -C ext PG_CONFIG=/usr/lib/postgresql/18/bin/pg_config           # Postgres on this host
# Postgres in Docker: build inside the server's own image so headers and libc match
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD":/src -w /src/ext --entrypoint make <postgres-image>
```

Requirements: PostgreSQL 15+ server with development headers (the extension uses `InitMaterializedSRF`,
`MarkGUCPrefixReserved`), tested on 18.4. The extension does not link PostGIS, GEOS, or CUDA — only the
source database needs PostGIS 3.x. Installation (`make install` on the host, or `docker cp` of
`gpu_spatial.so`, `.control`, and `--0.1.sql` into the server's `pkglibdir`/`sharedir`) needs no
`shared_preload_libraries` entry and no server restart; the library loads on first use.

## Runtime configuration

### Database role and token

The daemon reads layers through its own libpq connection (`--conninfo`), so it must point at the same
database the extension is installed in, and should use a dedicated read-only role:

```sql
create role gpujoind_ro login password '...';      -- or a trust / peer / .pgpass rule
grant pg_read_all_data to gpujoind_ro;             -- loads are read-only (binary COPY, TID range scans)
```

The shared token (e.g. `head -c 32 /dev/urandom | base64 > /etc/gpujoind/token`, mode 600) is passed to the
daemon via `--token-file` and to Postgres via the `gpu_spatial.token` GUC.

### Daemon flags

`gpujoind --conninfo CONNINFO [--socket PATH] [--tcp HOST:PORT] [--threads N] [--token-file FILE]`
(`daemon/gpujoind.cu` `main`):

| Flag | Meaning |
| --- | --- |
| `--conninfo` | libpq connection string used for layer loads; **required** — the daemon exits without it |
| `--socket PATH` | unix socket; defaults to `/tmp/gpujoind.sock`, created mode 0666 |
| `--tcp HOST:PORT` | additionally listen on IPv4 TCP (e.g. the Docker bridge gateway); requires `--token-file` |
| `--threads N` | parallel COPY connections per load (default 16) |
| `--token-file FILE` | first line becomes the shared auth token; empty file is a startup error |

The GPU is selected with `CUDA_VISIBLE_DEVICES`. Typical production invocation (systemd unit lives in
[docs/technical-details.md](https://github.com/landstats-us/postgis-cuda/blob/main/docs/technical-details.md#install)):

```sh
CUDA_VISIBLE_DEVICES=0 ./build/gpujoind --conninfo "host=db-host dbname=landstats user=gpujoind_ro" \
    --socket /run/gpu_spatial/gpujoind.sock --token-file /etc/gpujoind/token --threads 16
```

For local development, `scripts/dev_daemon.sh` restarts the daemon against the dev instance (port 5434) on
GPU 3 (`GPU=` to override), reuses `run/gpujoind.token` when present (exporting
`PGOPTIONS="-c gpu_spatial.token=..."`), waits for the socket and a successful `gpu_status()`, then loads
the standard `parcels`, `counties`, and `addresses` test layers.

### Pointing Postgres at the daemon

As a superuser, after `create extension gpu_spatial;`:

```sql
alter system set gpu_spatial.daemon = 'unix:/run/gpu_spatial/gpujoind.sock';   -- or 'tcp:172.25.0.1:7433'
alter system set gpu_spatial.token = '<contents of /etc/gpujoind/token>';
select pg_reload_conf();
select gpu_status();                          -- device, free memory, loaded layers
```

Both GUCs are `PGC_SUSET` with `GUC_SUPERUSER_ONLY`; the token is additionally `GUC_NO_SHOW_ALL`. The
default daemon address is `unix:/var/run/gpu_spatial/gpujoind.sock`; the value must start with `unix:` or
`tcp:`. For a socket, the Postgres server process must be able to open it (bind-mount
`/run/gpu_spatial` into a container); for TCP, keep the port firewalled to the Postgres host. Health checks
and monitoring can poll `gpu_status()`; `gpu_layers()` / `gpu_layers_json()` list resident layers and
`gpu_last_stats()` gives timings of the last call.

### Request flow

```mermaid
sequenceDiagram
    participant SQL as Postgres backend (gpu_spatial.so)
    participant D as gpujoind
    participant PG as Postgres (libpq COPY)
    SQL->>D: connect to gpu_spatial.daemon address
    SQL->>D: request: magic, op, nargs, token arg, op args
    D->>D: constant-time token compare, else close connection
    alt load or load_query op
        D->>PG: parallel binary COPY over --threads connections
        PG-->>D: EWKB rows
        D->>D: dedup, subdivision, upload, build BVH (one GPU job)
    else join op
        D->>D: GPU join under g_gpu mutex (one GPU job)
        D-->>SQL: streamed row frames, then JSON stats
    end
    D-->>SQL: GSP_OK status plus JSON result
```

Caption: one request per connection; every request carries the token, and loads reach back into Postgres
over the daemon's own `--conninfo`.

## Operational constraints

- **One daemon per GPU, one job at a time.** A `std::mutex g_gpu` serializes all GPU work in the daemon;
  concurrent SQL callers queue. Scale by running separate daemons on separate GPUs, not by parallel
  requests.
- **Host RAM at load peak.** Layer loads stage roughly 0.75 KB per polygon row on the host (raw geometry,
  dedup and subdivision copies); the full 162M-row parcel load peaked at 119 GB RSS. Point layers are far
  cheaper.
- **GPU memory budget.** Resident layers cost about 16 bytes per vertex + ~100 bytes per polygon +
  32 bytes per point; join scratch runs 4–30 GB depending on operation (bounded by `JoinOpts::max_pairs`,
  128M candidate pairs per batch). All 162M parcels (65 GB) + 161M addresses (4.9 GB) fit on a 141 GB H200;
  the full US parcel table plus scratch needs a 96 GB+ part or lower `max_pairs` on an 80 GB H100.
- **Layers are GPU-memory-only snapshots.** After a daemon restart every layer must be re-loaded with
  `gpu_load`; a layer is not synced with later changes to the base table — re-run `gpu_load` with the same
  name to refresh it (the old copy keeps serving queries until the new one is ready).
- **Load cost is per-layer, query cost is per-request.** A one-time load (e.g. 2.4 s for LA's 2.4M parcels,
  ~6 min for the full 162M-row table) serves unlimited queries; queries carry a ~25 ms fixed per-request
  cost from scratch allocation.

## Security model

The threat model: the daemon runs SQL with its own credentials and executes GPU work, so anything that can
reach it must be authenticated and its database privileges must be minimal.

- **Read-only database role.** The daemon connects as a role granted `pg_read_all_data`; loads are read-only
  (`COPY (SELECT ...) TO STDOUT (FORMAT binary)` and TID range scans). The daemon never writes to the
  database.
- **Shared token gates every request.** Every protocol request carries the token as its first argument; the
  daemon compares it in constant time and closes the connection on mismatch. `--token-file` with an empty
  file is a startup error, and the daemon refuses to start with `--tcp` and no token
  ("the daemon runs SQL with its own credentials"). The extension sends whatever `gpu_spatial.token` holds
  (empty when unset), so an untokened daemon only makes sense on a tightly restricted socket.
- **Socket vs TCP.** The unix socket is created mode 0666 — file permissions do not gate it; the token is
  the access control. TCP additionally requires the token at startup and should be firewalled to the
  Postgres host (e.g. bind to the Docker bridge gateway).
- **Postgres-side least privilege.** Both GUCs are superuser-only, so ordinary sessions use the daemon
  address and token without being able to read or change them; `gpu_spatial.token` is hidden from
  `SHOW ALL`. The extension control file marks it `superuser = true`. In SQL, `gpu_load`, `gpu_load_query`
  and `gpu_unload` are `REVOKE`d from `PUBLIC` (superuser-only), while the query functions are open to all
  roles.

Together these mean: a stolen socket path is useless without the token; a compromised non-superuser session
can run read-only GPU queries but cannot load/unload layers or repoint the daemon; and the daemon's own
database access cannot modify data even if the daemon itself is compromised at the query level.

Validation of built binaries against PostGIS ground truth (`scripts/validate.sh`) is documented on the
[validation and benchmarks](../testing/validation-and-benchmarks.md) page.
