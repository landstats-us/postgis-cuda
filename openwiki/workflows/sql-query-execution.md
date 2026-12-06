---
type: "Reference"
title: "Workflow: executing a SQL spatial query end-to-end"
openwiki_generated: true
verified:
  - by: openwiki/0.9.0
    at: 2026-12-06T13:53:57.766Z
sources:
  - id: openwiki-source-274b73d2eecc3b7e764b27b6
    resource: repo://daemon/gpujoind.cu
  - id: openwiki-source-17981ac565a98058a2afc6b5
    resource: repo://daemon/protocol.h
  - id: openwiki-source-3653398c29d5c52ced6adf58
    resource: repo://engine/buffer.cuh
  - id: openwiki-source-af92885d29717724be4cde4d
    resource: repo://engine/engine.cuh
  - id: openwiki-source-b390409830f52206d24dd435
    resource: repo://ext/gpu_spatial--0.1.sql
  - id: openwiki-source-6566a1dfda99e02b9d01d4ba
    resource: repo://ext/gpu_spatial.c
  - id: openwiki-source-4ef7086100a5243fb658a7aa
    resource: repo://scripts/validate.sh
generated: { by: "openwiki/0.9.0", at: "2026-12-06T13:53:57.766Z" }
---


# Workflow: executing a SQL spatial query end-to-end

This page follows one `gpu_join(...)` / `gpu_dwithin(...)` call from the SQL text
<!-- openwiki: broken internal link [../repo/ext/gpu_spatial.c] file "../repo/ext/gpu_spatial.c" does not exist. Fix the href or restore the target, then delete this comment. -->
to Postgres rows and back. The extension ([ext/gpu_spatial.c](../repo/ext/gpu_spatial.c)) is a thin
client: no CUDA or PostGIS linkage in the backend. The daemon
<!-- openwiki: broken internal link [../repo/daemon/gpujoind.cu] file "../repo/daemon/gpujoind.cu" does not exist. Fix the href or restore the target, then delete this comment. -->
([daemon/gpujoind.cu](../repo/daemon/gpujoind.cu)) owns the GPU, keeps named layers resident across sessions,
<!-- openwiki: broken internal link [../repo/engine/engine.cuh] file "../repo/engine/engine.cuh" does not exist. Fix the href or restore the target, then delete this comment. -->
and executes the join. The engine ([engine/engine.cuh](../repo/engine/engine.cuh),
<!-- openwiki: broken internal link [../repo/engine/buffer.cuh] file "../repo/engine/buffer.cuh" does not exist. Fix the href or restore the target, then delete this comment. -->
[engine/buffer.cuh](../repo/engine/buffer.cuh)) provides the batched BVH-traverse / refine / compact
kernel pipeline with a per-batch host callback. The wire format is defined once in
<!-- openwiki: broken internal link [../repo/daemon/protocol.h] file "../repo/daemon/protocol.h" does not exist. Fix the href or restore the target, then delete this comment. -->
[daemon/protocol.h](../repo/daemon/protocol.h) and shared by both sides.

## Sequence diagram

```mermaid
sequenceDiagram
    participant P as psql
    participant SRF as gpu_join SRF (ext C)
    participant C as gsp_connect socket
    participant H as daemon handle()
    participant E as join_stream GPU kernels
    participant CB as host callback + send_parallel
    participant TS as tuplestore

    P->>SRF: SELECT * FROM gpu_join(a, b, true, 'all')
    SRF->>C: gsp_open / gsp_connect (unix: or tcp:)
    SRF->>C: gsp_send_request GSP_OP_JOIN (token + layer_a, layer_b, want_area, self_pairs)
    C->>H: header magic, op, nargs then length-prefixed args
    H->>H: constant-time token check, then g_gpu lock (one GPU job at a time)
    H-->>SRF: GSP_OK status, streaming = true
    H->>E: join_stream(P, R, bvh, params, opts, callback)
    loop probe batches until cancel or done
        E->>E: k_traverse BVH candidates, k_refine exact tests, compact
        E->>CB: pairs + areas D2H into pinned buffer, callback
        CB->>C: parallel frame encoding, send_parallel writes frames
    end
    H-->>SRF: end_stream (u32 0) then JSON stats string
    SRF->>TS: join_row per row, tuplestore_putvalues
    SRF-->>P: materialized SRF rows
    SRF->>SRF: set_last_stats(json) for gpu_last_stats()
```

Caption: one `gpu_join` call: the SRF opens a connection, sends the JOIN request after the auth
token, the daemon streams frame batches from the GPU join loop, and the client materializes rows
into a tuplestore and stores the final stats JSON.

## 1. SQL entry and argument marshalling

`gpu_join(a, b, with_area, self_pairs)` is a C SRF declared with `ROWS 1000000` and `STRICT`
<!-- openwiki: broken internal link [../repo/ext/gpu_spatial--0.1.sql] file "../repo/ext/gpu_spatial--0.1.sql" does not exist. Fix the href or restore the target, then delete this comment. -->
([ext/gpu_spatial--0.1.sql](../repo/ext/gpu_spatial--0.1.sql)). `gpu_join` converts its four
arguments to strings (booleans become `"1"`/`"0"`) and calls
`srf_call(fcinfo, GSP_OP_JOIN, 4, args, join_row)`
<!-- openwiki: broken internal link [../repo/ext/gpu_spatial.c] file "../repo/ext/gpu_spatial.c" does not exist. Fix the href or restore the target, then delete this comment. -->
([ext/gpu_spatial.c](../repo/ext/gpu_spatial.c)). `gpu_intersects` and `gpu_intersection_area` are
plain SQL wrappers over `gpu_join`. `gpu_dwithin(a, b, distance, self_pairs)` goes through the same
path with `GSP_OP_DWITHIN` and six args: mode `"dwithin"`, `dist_a` formatted with `%.17g`,
`dist_b = "0"`, and `self_pairs`; `f8_arg` rejects non-finite distances before anything is sent.
`gpu_intersects_buffered` uses mode `"buffer"` with both distances.

## 2. Client connection and request encoding

`srf_call` calls `InitMaterializedSRF(fcinfo, 0)` first, so rows accumulate in a tuplestore, then
opens a connection via `gsp_open` → `gsp_connect`. `gpu_spatial.daemon` (PGC_SUSET, default
`unix:/var/run/gpu_spatial/gpujoind.sock`) selects a unix socket or `tcp:host:port`
<!-- openwiki: broken internal link [../repo/ext/gpu_spatial.c] file "../repo/ext/gpu_spatial.c" does not exist. Fix the href or restore the target, then delete this comment. -->
([ext/gpu_spatial.c](../repo/ext/gpu_spatial.c)). `gsp_connect` raises
`ERRCODE_CONNECTION_FAILURE` with `errmsg("could not connect to gpujoind at ...")`; on the unix path
it adds the hint *"Start gpujoind or set gpu_spatial.daemon."* The socket is plain blocking I/O with
a 1 MiB read buffer (`char buf[1 << 20]` inside `GspConn`); `gsp_fill` polls with 100 ms timeouts
and calls `CHECK_FOR_INTERRUPTS()` each round, so a query cancel or backend shutdown aborts the read
loop.

<!-- openwiki: broken internal link [../repo/daemon/protocol.h] file "../repo/daemon/protocol.h" does not exist. Fix the href or restore the target, then delete this comment. -->
`gsp_send_request` builds the request per [daemon/protocol.h](../repo/daemon/protocol.h):
`u32 GSP_MAGIC, u32 op, u32 nargs+1`, then the length-prefixed auth token from
`gpu_spatial.token` (superuser-only, never shown), then each op argument as `u32 len + bytes`.
After the request the client expects `u32 GSP_OK` (or `GSP_ERR` + message): `gsp_check_status` turns
a `GSP_ERR` into `ereport(ERROR, "gpujoind: <message>")` — this is where a **bad token** or an
unknown layer surfaces as a SQL error.

## 3. Daemon side: handle(), auth, and the GPU lock

`gpujoind` accepts one connection per thread (`handle()` in a detached `std::thread`,
`SIGPIPE` ignored, `TCP_NODELAY` set on accepted TCP sockets) and listens on the unix socket plus
optionally TCP; `--tcp` requires `--token-file` because the daemon runs SQL with its own
<!-- openwiki: broken internal link [../repo/daemon/gpujoind.cu] file "../repo/daemon/gpujoind.cu" does not exist. Fix the href or restore the target, then delete this comment. -->
credentials ([daemon/gpujoind.cu](../repo/daemon/gpujoind.cu)). `handle()` reads the 12-byte header,
rejects a wrong magic or more than 64 args, reads the length-prefixed args (each capped at 64 MiB),
then authenticates: `args[0]` is compared to `g_token` in **constant time** (XOR-accumulate over the
token length, size mismatch folded in) and then dropped from the arg list. A mismatch logs
`rejected request: bad token`, sends `GSP_ERR "authentication failed"`, and closes.

Op dispatch reaches `op_join` (or `op_dwithin`, `op_relate`, `op_cluster`). These validate args
(`self_pairs` must be `'all'` or `'distinct'`; point × point joins are rejected; polygon × point is
swapped to run as point × polygon while output order `(a_id, b_id)` is preserved), then take the
`g_gpu` mutex — **one GPU job at a time for the whole daemon**. Only after the lock do they send
`GSP_OK` and set `c.streaming = true`, which changes the error wire format (see below).

## 4. GPU execution: batched traverse → refine → compact

<!-- openwiki: broken internal link [../repo/engine/engine.cuh] file "../repo/engine/engine.cuh" does not exist. Fix the href or restore the target, then delete this comment. -->
The polygon path calls `join_stream` ([engine/engine.cuh](../repo/engine/engine.cuh)); the distance
<!-- openwiki: broken internal link [../repo/engine/buffer.cuh] file "../repo/engine/buffer.cuh" does not exist. Fix the href or restore the target, then delete this comment. -->
path calls `buffer_join_stream` ([engine/buffer.cuh](../repo/engine/buffer.cuh)), which dispatches to
`dwithin_join_stream` (mode `DWITHIN`) or `erode_join_stream` (negative buffers); point layers use
`join_points_stream` / `points_buffer_join_stream`. All follow the same driver shape:

- The probe set is processed in batches of `batch_q` (default 2^22 geometries); subdivide pieces of
  one parent geometry are kept in one sub-batch. `JoinOpts.cancel` (a pointer to `Conn::broken`) is
  checked between batches.
- `k_traverse` walks the probe boxes against the build side's BVH and emits candidate pairs;
  candidate counts come back to host, and sub-ranges are packed so each refine launch stays under
  `max_pairs` (default 128 Mi pairs) to bound GPU scratch. For self-joins `upper = true` makes
  traverse produce only the upper triangle (`a <= b`).
- `k_refine` does exact intersection tests (shared-memory edge buffers; "heavy" oversized pairs are
  rerouted through `run_heavy`'s tile pipeline). For dwithin, `k_dwithin` expands probe boxes by the
  distance in meters and tests geography distances, with a heavy-pair fallback.
- On device the hits are compacted (`cub::DeviceSelect::Flagged`) and — when either side is
  subdivided — piece pairs are folded into parent pairs (`k_parent_keys` + radix sort + reduce),
  summing intersection areas. Then results are copied into **pinned host buffers** and the host
  callback `cb(pairs, areas, relate, n)` fires per sub-batch, so GPU work and host
  encode/send overlap across batches.

## 5. Row frames and parallel host-side encoding

The daemon callback for `op_join` calls `send_parallel`
<!-- openwiki: broken internal link [../repo/daemon/gpujoind.cu] file "../repo/daemon/gpujoind.cu" does not exist. Fix the href or restore the target, then delete this comment. -->
([daemon/gpujoind.cu](../repo/daemon/gpujoind.cu)): the batch is split into up to
`threads × 4` slices, each encoded by an OpenMP thread into an independent `FrameBuf` holding
complete frames (each frame is `u32 nrows` followed by rows, auto-closing every 1 MiB), then the
buffers are written to the socket **in order**. Join rows are `u16 len, bytes a_id, u16 len, bytes
<!-- openwiki: broken internal link [../repo/daemon/protocol.h] file "../repo/daemon/protocol.h" does not exist. Fix the href or restore the target, then delete this comment. -->
b_id, f64 area` ([daemon/protocol.h](../repo/daemon/protocol.h)); dwithin rows carry the same shape
but the area field is **always NaN** because no area is requested (`pair_row` on the client skips
those 8 bytes). When `c.broken` becomes true mid-stream (client cancelled or disconnected),
`send_parallel`/`write_full` stop and the daemon skips the trailing stats frame — it logs
`"(client went away)"`.

When the join finishes, `end_stream` sends `u32 0` (end marker) followed by the JSON stats string
(counts, candidates, hits, `traverse_ms`, `refine_ms`, `compact_ms`, `d2h_ms`,
`host_encode_send_s`, `total_s`, and for stats-only runs `stats_only:true` plus `area_sum` when
requested).

## 6. Client streaming back into tuples

<!-- openwiki: broken internal link [../repo/ext/gpu_spatial.c] file "../repo/ext/gpu_spatial.c" does not exist. Fix the href or restore the target, then delete this comment. -->
`stream_rows` ([ext/gpu_spatial.c](../repo/ext/gpu_spatial.c)) loops: `n = gsp_u32()`; `n == 0` ends
the stream, `n == GSP_FRAME_ERR` (0xFFFFFFFF) is followed by a length-prefixed message and raises
`ereport(ERROR, "gpujoind: ...")`; otherwise each row is decoded by the op's row function and
emitted with `tuplestore_putvalues`. `join_row` reads the two ids through shared static `IdBuf`
buffers (safe because the tuplestore copies the datums) and maps a NaN area to SQL `NULL`. After the
loop `set_last_stats` copies the stats JSON into `TopMemoryContext`, which is what
`gpu_last_stats()` returns (NULL if no join has run yet in this backend). `srf_call` wraps the whole
stream in `PG_TRY`/`PG_FINALLY` and closes the fd in the finally block — on cancel the daemon sees
the closed socket, its next write sets `broken`, and `join_stream` stops between batches.

## 7. Id emission rules: dedup expansion and self-pairs

Layers loaded with `dedup` (the default) store identical geometries once. The daemon keeps
`moff`/`midx` offsets, so every GPU pair of *distinct-geometry* ids is expanded on the host to the
cross product of its member row ids before encoding (`Layer::members`, used inside the
`send_parallel` encoders). The stats-only paths mirror this with `msize()` counting instead of
emitting rows, so `rows` in stats always counts expanded member rows.

Self-joins (`layer_a == layer_b`, `same = true`) run with `upper = true` so each unordered pair is
tested once; the mirroring/ordering rules in `op_join` (identical in `op_relate` and `op_dwithin`)
are:

- `self_pairs = 'all'`: emit both `(ra, rb)` and the mirror `(rb, ra)`; the diagonal (a geometry
  paired with itself, `p[i].x == p[i].y`) is emitted once.
- `self_pairs = 'distinct'`: drop a row joined with itself (`ra == rb`) and, on the diagonal, keep
  only `ra < rb` so unordered pairs appear once each; the surviving row is ordered by member
  (load-order) id, `lo = min(ra, rb)` first — the tiebreak documented as "a_id ordered before b_id
  by load order" in the SQL definition.

For dwithin frames the area column is always NaN (the protocol notes "always NaN for DWITHIN"), so
the SRF returns just `(a_id, b_id)` pairs.

## 8. Failure paths summary

| Failure | Where | What the caller sees |
| --- | --- | --- |
| Daemon not listening / bad address | `gsp_connect` (ext) | `ERROR ERRCODE_CONNECTION_FAILURE "could not connect to gpujoind at ..."`; unix path adds hint `Start gpujoind or set gpu_spatial.daemon.` |
| Auth rejection (token mismatch) | daemon `handle()` | `GSP_ERR "authentication failed"` → client `ereport ERROR "gpujoind: authentication failed"`; connection closed |
| Unknown layer / bad args | `op_join` / `op_dwithin` before streaming | `GSP_ERR` with the thrown message → SQL `ERROR` via `gsp_check_status` |
| Exception after `GSP_OK` was sent (streaming started) | daemon catch in `handle()` | because `c.streaming` is true, `GSP_FRAME_ERR (0xFFFFFFFF)` + message; client `stream_rows` raises `ERROR "gpujoind: <message>"` mid-tuplestore |
| Query cancel / client disconnect | `Conn::broken` set by a failed write; also `join_stream`'s `cancel` check between batches | GPU loop stops at the next batch boundary, no stats frame, daemon logs "(client went away)"; backend raises the cancel error |
| Backend dies mid-stream | socket close | daemon's next write fails, sets `broken`, stops work |

Note the two-channel error protocol: errors *before* any result bytes are `GSP_ERR`; once the daemon
has committed to streaming (it has sent `GSP_OK`), an error must travel *inside* the stream as a
`GSP_FRAME_ERR` frame, because the client is already reading frames.

## 9. Performance-relevant mechanics

- **1 MiB client read buffer**: `GspConn::buf` is `1 << 20` bytes; the daemon also chunks its frames
  at 1 MiB (`FrameBuf::row_done`), keeping per-frame memory bounded on both sides.
- **TCP_NODELAY** is set on every accepted connection (unix sockets don't need it), minimizing
  latency for the many small frame writes.
- **Parallel host-side frame encoding**: `send_parallel` splits a result batch across OpenMP threads
  into independent complete-frame buffers and sends them in order, so wire encoding overlaps GPU
  work of the next batch. `host_encode_send_s` in the stats isolates this cost.
- **Pinned host buffers** (`PinnedBuf`, grow-only `cudaHostAlloc`) make the per-batch device-to-host
  copy of pairs/areas fast (`d2h_ms`).
- **Stats-only variants**: `gpu_join_stats`, `gpu_dwithin_stats`, and `gpu_intersects_buffered_stats`
  append the extra `"stats"` argument; the daemon runs the full GPU join but its callback only
  accumulates counts (and area sums for joins) in parallel reductions and never encodes or sends
  rows — the client asserts no rows arrive and returns the stats JSON directly. These are the cheap
  way to get row counts and `area_sum` without pulling results into Postgres.
- **Serialized GPU access**: the `g_gpu` mutex means concurrent SQL sessions queue behind each other
  for GPU work; connection handling itself is threaded and non-blocking.

## Correctness context

Engine pair-level results are validated against PostGIS ground truth in
<!-- openwiki: broken internal link [../repo/scripts/validate.sh] file "../repo/scripts/validate.sh" does not exist. Fix the href or restore the target, then delete this comment. -->
[scripts/validate.sh](../repo/scripts/validate.sh), including dwithin pair sets (`--dwithin`) and
self-join (`SELFJOIN=1`) modes, so the streaming/encoding layer above can be trusted to reproduce
engine output faithfully.
