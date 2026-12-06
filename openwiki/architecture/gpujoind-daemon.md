---
type: "Reference"
title: "gpujoind daemon internals"
openwiki_generated: true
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
  - id: openwiki-source-af92885d29717724be4cde4d
    resource: repo://engine/engine.cuh
generated: { by: "openwiki/0.9.0", at: "2026-12-06T13:53:57.766Z" }
---


# gpujoind daemon internals

`gpujoind` (`daemon/gpujoind.cu`) is a single-purpose daemon that owns one GPU and serves the `gpu_spatial` Postgres extension. It keeps a set of named, resident spatial "layers" and answers spatial-join style requests over a unix socket and, optionally, TCP. The request/response encoding is defined in [protocol.h](../../daemon/protocol.h) and described in detail in the [Wire Protocol](wire-protocol.md) page; this page covers the daemon side: process lifecycle, state, dispatch, and the concurrency model.

## Process lifecycle and CLI

`main` parses flags, initializes the GPU, then runs a `poll`-based accept loop forever:

| Flag | Meaning |
| --- | --- |
| `--conninfo CONNINFO` | libpq connection string used to load layers; **required**, the daemon exits without it. |
| `--socket PATH` | unix socket path; defaults to `/tmp/gpujoind.sock`, created with mode 0666 and unlinked first. |
| `--tcp HOST:PORT` | additionally listen on IPv4 TCP; **requires `--token-file`** because the daemon runs SQL with its own credentials. |
| `--threads N` | number of parallel libpq COPY connections for layer loads (default 16, stored in `g_threads`). |
| `--token-file FILE` | read the first line as the shared auth token; an empty token file is a startup error. Without this flag the daemon runs unauthenticated. |

The GPU is selected with `CUDA_VISIBLE_DEVICES`. At startup the daemon queries device properties and calls `cudaFree(0)` to force CUDA context creation, logging device name, compute capability, and free/total memory. `SIGPIPE` is ignored so `send(..., MSG_NOSIGNAL)` on a vanished client returns an error instead of killing the process.

The accept loop is a single thread blocked in `poll` over the listener fds. On each readable listener it `accept`s, sets `TCP_NODELAY` on the accepted socket, and hands the fd to a **detached `std::thread` running `handle(fd)`** — one connection in flight per thread, one request per connection, no connection pooling or multiplexing.

<!-- openwiki: mermaid parse failed and this diagram was converted to a text fence so it does not break rendering. Fix the diagram source and restore the mermaid fence. Parser error: Parse error on line 9: ...p, args; check token HD->>LD: LOAD: Expecting '()', 'SOLID_OPEN_ARROW', 'DOTTED_OPEN_ARROW', 'SOLID_ARROW', 'SOLID_ARROW_TOP', 'SOLID_ARROW_BOTTOM', 'STICK_ARROW_TOP', 'STICK_ARROW_BOTTOM', 'SOLID_ARROW_TOP_DOTTED', 'SOLID_ARROW_BOTTOM_DOTTED', 'STICK_ARROW_TOP_DOTTED', 'STICK_ARROW_BOTTOM_DOTTED', 'SOLID_ARROW_TOP_REVERSE', 'SOLID_ARROW_BOTTOM_REVERSE', 'STICK_ARROW_TOP_ -->
```text
sequenceDiagram
    participant EX as Postgres extension
    participant AC as Accept thread
    participant HD as Connection thread
    participant LD as load_layer
    participant GPU
    EX->>AC: connect, new fd
    AC->>HD: accept, detach thread handle(fd)
    HD->>HD: read magic, op, args; check token
    HD->>LD: LOAD: load_layer(conninfo, spec)
    LD-->>HD: host geometry plus ids
    HD->>GPU: lock g_gpu, upload, build BVH
    HD-->>EX: GSP_OK, layer JSON summary
```

Startup and load sequence for one connection: the accept loop never does CUDA or database work, and the connection thread does everything except wait for the next client.

## Layer registry

The daemon's entire dataset is `g_layers`, a `std::map<std::string, std::shared_ptr<Layer>>` guarded by the `g_reg` mutex. All readers (`get_layer`, `op_list`, `op_status`) and writers (`build_layer` swap-in, `DROP` erase) touch the map only under `g_reg`.

A `Layer` bundles everything about one resident dataset:

- **Identity and provenance**: `name`, `kind` (`"point"` or `"polygon"`), and a human-readable `source` (either `"table <rel> [where ...]"` or `"query"`), plus load knobs `subdiv` and `dedup`.
- **IDs**: `ids`, an `IdStore` — row ids packed into one string buffer with an offset vector, chosen because 157M uuids as `std::string` would cost ~12 GB of heap overhead. Row `r`'s id is `ids.data(r)` / `ids.len(r)`.
- **Counts and timing**: `rows`, `skipped` (null/type/empty breakdown is logged), `n_distinct`, and load timings `copy_s` (Postgres fetch), `prep_s` (dedup/subdivide), `upload_s` (device transfer). These are serialized into the JSON returned by LOAD and LIST.
- **Dedup map**: when dedup is on, identical geometries are merged; `moff`/`midx` form a CSR-style map from distinct geometry index to the member row ids. `Layer::members(g, f)` iterates the rows behind a geometry, and is the only way ops expand a geometry hit into output rows.
- **Subdivision map**: `parent_h` maps BVH pieces back to distinct geometries when `subdivide > 0` (used by `DSet.h_parent`).
- **GPU resources**: `d` (the `DSet` polygon set on device), `bvh` (the traversal `Bvh`), and `pts` (the `PSetD` point set for point layers).

The `Layer` destructor frees its GPU memory (`free_set`, `free_bvh`, `free_points`) **while holding `g_gpu`**, because CUDA deallocation must not race with a running job. This is safe under the shared_ptr design: `DROP` erases the map entry but an op that already holds a `get_layer` copy keeps the layer (and its device buffers) alive until that op finishes.

### Loading a layer (`build_layer`)

`LOAD` and `LOAD_QUERY` both funnel into `build_layer`, which:

1. Calls `load_layer` (in [loader.h](../../daemon/loader.h)) with `spec.threads = g_threads`. The loader plans one COPY chunk per (leaf partition, block range) — tables larger than `pages_per_chunk` (16384 pages) are split by `ctid` TID-range scans — and fetches chunks in parallel over N libpq connections, merging results in chunk order for determinism. Any error string aborts the load.
2. For **point** data: uploads the `xy` buffer via `upload_points` under `g_gpu` and records the timing.
3. For **polygon** data: optionally runs `dedup_set` (freeing the raw host buffers when dedup replaces them), optionally runs `subdivide_set` into pieces with `parent_h`, then takes a **device-memory precheck** under `g_gpu`: `cudaMemGetInfo` must show enough free memory for vertices, per-geometry arrays, BVH, and 2 GB of headroom, otherwise the load fails with an explicit "not enough GPU memory" error. Finally it uploads the set (`upload_set`, with the parent map when subdivided) and builds the BVH on device.
4. Publishes the layer: under `g_reg`, `g_layers[name]` is assigned the new shared_ptr; any previous layer for that name drops and is freed (by its destructor, taking `g_gpu`). Re-loading a layer name is therefore an atomic swap.

The [Layer Loading](../workflows/layer-loading.md) workflow page covers the COPY/TID-range mechanics in more depth.

## Concurrency model: one GPU job at a time

There is exactly one GPU-wide mutex, `g_gpu`. Every operation that touches CUDA — loads (`build_layer`), `op_join`, `op_cluster`, `op_relate`, `op_dwithin`, even the memory query in `op_status` — holds it for the duration. The consequence is the daemon's core invariant: **only one GPU job runs at a time**; concurrent connections serialize on `g_gpu`, and `DROP`'s layer destructor also serializes against jobs. Host-side work (JSON building, socket I/O for non-streaming ops, chunk planning) runs outside the lock, and the streaming ops interleave GPU batches with host encoding/sending *inside* the critical section (see below).

Two mutexes, strict roles:

- `g_reg` guards only the `g_layers` map (short critical sections, never held while doing CUDA or network work of substance).
- `g_gpu` serializes GPU work; layer *lookups* happen before `g_gpu` is taken, so a client holding a shared_ptr is insulated from registry changes.

## Request handling and op dispatch

`handle(fd)` reads a fixed 12-byte header (`magic`, `op`, `nargs` — magic must be `GSP_MAGIC`, arg count capped at 64), then each length-prefixed arg (each ≤ 64 MB). It authenticates with `args[0]` against `g_token` using a **constant-time compare** (length XOR byte XOR accumulation, no early exit), then strips the token; a mismatch logs "rejected request", replies `GSP_ERR "authentication failed"`, and closes. A malformed frame (bad magic, short read, oversized arg) closes the connection silently.

The op code then dispatches to a handler; the full arg lists are in [protocol.h](../../daemon/protocol.h):

| Op | Handler | Response |
| --- | --- | --- |
| `GSP_OP_LOAD` | `build_layer` (table mode, ≥7 args) | JSON layer summary |
| `GSP_OP_LOAD_QUERY` | `build_layer` (query mode, ≥4 args) | JSON layer summary |
| `GSP_OP_DROP` | erase from `g_layers` under `g_reg`, replying `"true"`/`"false"` | JSON |
| `GSP_OP_LIST` | `op_list`: each layer's `json()` under `g_reg` | JSON array |
| `GSP_OP_STATUS` | `op_status`: device name/cc, free/total memory, layer names (takes `g_gpu` then `g_reg`) | JSON |
| `GSP_OP_JOIN` | `op_join` | row stream + stats |
| `GSP_OP_CLUSTER` | `op_cluster` | row stream + stats |
| `GSP_OP_RELATE` | `op_relate` | row stream + stats |
| `GSP_OP_DWITHIN` | `op_dwithin` | row stream + stats |

An unknown op code replies `GSP_ERR "unknown op"`.

### Streaming ops and `Conn`

The `Conn` struct wraps the fd and carries two pieces of state: `broken` (an `std::atomic<bool>` set when a send fails) and `streaming` (set once a result stream has begun, after which any error **must** be sent as a `GSP_FRAME_ERR` frame rather than a leading `GSP_ERR`, because the client is mid-parse). `write_full` uses `MSG_NOSIGNAL` and stops on `broken`; `end_stream` terminates a stream with a zero-count frame plus the JSON stats.

The four spatial ops follow a common shape: validate args and layer kinds, look up layers, take `g_gpu`, reply `GSP_OK`, set `c.streaming = true`, then run a streaming engine callback whose lambda expands each finished batch of GPU hits into complete row frames and writes them out — all while still holding `g_gpu`:

- `op_join` runs `join_points_stream` (point × polygon; polygon × point is auto-swapped, point × point is rejected) or `join_stream` (polygon × polygon, with `want_area` refine params). Self-joins set `jo.upper = true` so each unordered pair is tested once and rows are mirrored on output. A `stats` mode runs the join but returns only counts/area sums, encoded on host with OpenMP reductions instead of sending rows.
- `op_cluster` runs `cluster_intersecting` on a polygon layer, expands distinct-geometry cluster roots to per-row dense labels via `Layer::members`, and streams `(id, cluster)` rows.
- `op_relate` validates the optional 9-character DE-9IM pattern, computes DE-9IM codes during the join (`want_relate`), and streams `(a_id, b_id, 9-char matrix)` rows, filtering by pattern and transposing codes for swapped self-join pairs.
- `op_dwithin` translates `dwithin`/`buffer` modes into a `BufferQuery` (DWITHIN, or ERODE for negative "both ≤ 0" buffer intersects, rejecting opposite-sign buffers), and may allocate a temporary device mask (`need_self`) for the distinct self-erode case, freed on both success and exception paths.

Batched results are encoded by `send_parallel`: an OpenMP `parallel for` splits the batch into `min(n, 4·threads)` independent `FrameBuf` buffers, each assembling complete frames (auto-flushed at 1 MiB), then the buffers are `write_full`-sent **in order**. This overlaps row encoding with GPU progress without reordering rows.

### Failure semantics: dropped clients

A client that vanishes (Postgres backend restart, network cut) sets `c.broken`. Every streaming op passes `jo.cancel = &c.broken` as `JoinOpts::cancel`, which the engine checks between traversal/refine batches; the GPU job aborts instead of computing results nobody will read, and the handler skips `end_stream` and logs "(client went away)". Errors thrown anywhere in a handler are caught in `handle`: they are logged, and surfaced as `GSP_FRAME_ERR` + message if `c.streaming` is already true, otherwise as a leading `GSP_ERR` + message. The fd is closed either way, so one bad request never affects other connections — except through `g_gpu`, since a stuck or oversized job blocks every other GPU op by design.

## Extension points and operational notes

- **Adding an op**: add a code to the enum in `protocol.h`, a case in `handle`'s switch, and a handler that follows the take-`g_gpu`-then-stream pattern (or returns JSON for non-streaming ops).
- **Scaling out**: the daemon is deliberately single-GPU and serial; throughput comes from large resident layers and parallel in-kernel traversal, not from concurrent jobs. GPU choice is an deployment concern via `CUDA_VISIBLE_DEVICES`.
- **Security posture**: no `--token-file` means no authentication — acceptable only on a 0666 unix socket inside a trusted host; `--tcp` is refused without a token because the daemon executes arbitrary-ish SQL fragments (`filter`, `sql` args) with its own credentials. See [Build & Deploy](../operations/build-deploy.md) for deployment details and the [Overview](overview.md) for where the daemon sits in the system.
