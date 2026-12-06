---
type: "Reference"
title: "Quickstart: navigating the postgis-cuda wiki"
openwiki_generated: true
verified:
  - by: openwiki/0.9.0
    at: 2026-12-06T13:53:57.766Z
sources:
  - id: openwiki-source-274b73d2eecc3b7e764b27b6
    resource: repo://daemon/gpujoind.cu
  - id: openwiki-source-17981ac565a98058a2afc6b5
    resource: repo://daemon/protocol.h
  - id: openwiki-source-b2a076761bd5baac885e314f
    resource: repo://docs/technical-details.md
  - id: openwiki-source-2e12eab86b6756519da9c4f3
    resource: repo://engine/harness.cu
  - id: openwiki-source-b390409830f52206d24dd435
    resource: repo://ext/gpu_spatial--0.1.sql
  - id: openwiki-source-6566a1dfda99e02b9d01d4ba
    resource: repo://ext/gpu_spatial.c
  - id: openwiki-source-23775c3de52f3ab95a13cb8b
    resource: repo://README.md
  - id: openwiki-source-925b7a110ff35690ed435774
    resource: repo://scripts/build_daemon.sh
  - id: openwiki-source-6cd62166c0c56d23790e07a5
    resource: repo://scripts/truth.sh
  - id: openwiki-source-4ef7086100a5243fb658a7aa
    resource: repo://scripts/validate.sh
  - id: openwiki-source-a57db223dcfd76120373b089
    resource: repo://tools/gsp_cat.c
generated: { by: "openwiki/0.9.0", at: "2026-12-06T13:53:57.766Z" }
---


# Quickstart: navigating the postgis-cuda wiki

postgis-cuda runs PostGIS-equivalent spatial joins on NVIDIA GPUs: geometry layers are loaded once
from Postgres into GPU memory by the **gpujoind** CUDA daemon, and a thin **gpu_spatial** Postgres
extension turns SQL calls (`gpu_join`, `gpu_dwithin`, `gpu_relate`, …) into requests to that daemon
over a token-gated unix socket or TCP connection. Results are validated pair-for-pair against
PostGIS 3.6 in FP64 — the GPU returns the same rows PostGIS does, only far faster.

## The two-component split

The system is deliberately two pieces, and every wiki page below maps onto this split:

* **gpujoind** (`daemon/`, with the CUDA engine in `engine/`) — a standalone daemon that owns one
  GPU, loads layers from the database over libpq, and keeps them resident in GPU memory. It is built
  and run separately from Postgres.
* **gpu_spatial** (`ext/`) — a plain-C Postgres extension with no CUDA and no PostGIS linkage. It is
  a client only: it serializes SQL calls into daemon requests over the GSP wire protocol
  (`daemon/protocol.h` is shared by both sides) and streams results back as Postgres tuples.

The two processes can share a host (unix socket) or sit on different hosts (TCP, which requires the
shared token because the daemon runs SQL with its own read-only database credentials).

## Where the code lives

| Directory | Contents | Start with |
|---|---|---|
| `engine/` | CUDA engine (header-only): device layer format, LBVH, exact FP64 refinement, subdivision, dedup, union-find clustering, plus `harness.cu` (file-based test/benchmark driver) | [CUDA join engine](concepts/join-engine.md) |
| `daemon/` | `gpujoind.cu`: layer registry, libpq loader, socket server; `protocol.h` is the wire format | [gpujoind daemon internals](architecture/gpujoind-daemon.md) |
| `ext/` | The `gpu_spatial` Postgres extension: SQL surface, GUCs, and the C client | [Postgres extension](architecture/postgres-extension.md) |
| `scripts/` | Toolchain setup, daemon/engine builds, PostGIS ground truth, validation, benchmarks | [Validation and benchmarks](testing/validation-and-benchmarks.md) |
| `tools/` | `gsp_cat.c`: raw wire-protocol client for throughput tests and debugging | [Wire protocol](architecture/wire-protocol.md) |
| `docs/` | `technical-details.md`: the upstream technical reference (algorithms, benchmarks, install guide) | [Operations](operations/build-deploy.md) |

## Task → page routing

| I want to… | Read |
|---|---|
| Understand the whole system: two processes, resident layers, data flow | [System architecture overview](architecture/overview.md) |
| Understand the binary protocol between extension and daemon (framing, ops, streaming, token auth) | [GSP wire protocol and authentication](architecture/wire-protocol.md) |
| Change or debug the daemon: CLI flags, socket listeners, connection handling, the Layer registry, op dispatch | [gpujoind daemon internals](architecture/gpujoind-daemon.md) |
| Change the SQL API: functions, GUCs, or the C client in `ext/` | [gpu_spatial Postgres extension](architecture/postgres-extension.md) |
| Understand how geometry is stored host- and device-side (GSET/PSET, FP64 origin-relative coords, subdivision metadata) | [Geometry data model](concepts/geometry-data-model.md) |
| Understand or change the GPU algorithm: LBVH candidates, warp-per-pair exact refinement, dedup expansion | [CUDA join engine](concepts/join-engine.md) |
| Understand distance and buffer joins: `ST_DWithin` geography semantics, WGS84 metric frames, negative-buffer erosion, known fidelity gaps | [Distance and buffer joins](concepts/distance-and-buffer-joins.md) |
| Trace or change how a table becomes a resident GPU layer (`gpu_load`, COPY, EWKB parsing, orientation, subdivision, upload) | [Workflow: loading a layer](workflows/layer-loading.md) |
| Trace a single `gpu_join`/`gpu_dwithin` call end-to-end from SQL to GPU and back | [Workflow: executing a SQL spatial query](workflows/sql-query-execution.md) |
| Prove GPU results equal PostGIS, or run benchmarks | [Testing: validation harness, ground truth, benchmarks](testing/validation-and-benchmarks.md) |
| Build, install, run as a service, or understand the security model | [Operations: build, install, run, and security](operations/build-deploy.md) |

## Common starting paths

**New to the project.** Read [the architecture overview](architecture/overview.md) first, then the
[wire protocol page](architecture/wire-protocol.md) — `daemon/protocol.h` (about 45 lines with
comments) is the contract between the two halves and explains nearly everything else.

**Changing SQL-visible behavior** (`ext/gpu_spatial--0.1.sql` defines `gpu_load`, `gpu_join`,
`gpu_relate`, `gpu_dwithin`, `gpu_intersects_buffered`, `gpu_cluster_intersecting`, and the
status/stats helpers). Read [the extension page](architecture/postgres-extension.md), then
[query execution](workflows/sql-query-execution.md) to see how a call travels to the daemon.

**Touching GPU math.** The engine is header-only (`engine/engine.cuh`, `buffer.cuh`, `subdivide.h`,
`dedup.h`, `gset.h`). Read [the join engine page](concepts/join-engine.md) and
[the data model](concepts/geometry-data-model.md); test changes with the file harness
(`engine/harness.cu` via `scripts/build_engine.sh`) and `scripts/validate.sh` before trusting them —
see [testing](testing/validation-and-benchmarks.md).

**Deploying or operating.** [Build and deploy](operations/build-deploy.md) covers building
`gpujoind` (`scripts/build_daemon.sh`), the read-only database role, the shared token file, socket
vs TCP trade-offs, and the systemd service pattern.

## One minimal round trip, for orientation

```mermaid
sequenceDiagram
    participant PG as Postgres (gpu_spatial)
    participant D as gpujoind daemon
    participant G as GPU engine
    PG->>D: gpu_load request (token, table, options)
    D->>D: parallel COPY from Postgres (read-only role)
    D->>G: upload FP64 layer, resident in GPU memory
    D-->>PG: JSON load stats
    PG->>D: gpu_join request (layer A, layer B, options)
    D->>G: LBVH candidates + exact FP64 refinement
    D-->>PG: streamed row frames, then JSON stats
```

A SQL call becomes one daemon request; the daemon either answers immediately (load, status, list) or
streams row frames while the GPU refines candidates, and the extension turns those frames into
Postgres tuples. Both halves are documented in depth in
[wire protocol](architecture/wire-protocol.md) and
[query execution](workflows/sql-query-execution.md).

> **Note:** layers are snapshots — reload with `gpu_load` to refresh, and reload all layers after a
> daemon restart. See [layer loading](workflows/layer-loading.md).
