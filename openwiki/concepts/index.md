# Files

- [Distance and buffer joins (geography semantics)](distance-and-buffer-joins.md) - How ST_DWithin and negative-buffer intersects between lon/lat layers are computed in meters on the GPU — per-window WGS84 metric frames, UTM point-scale-factor emulation, and the fidelity gaps against PostGIS/GEOS.
- [Geometry data model](geometry-data-model.md)
- [CUDA join engine: LBVH candidates and exact refinement](join-engine.md) - The GPU core of postgis-cuda: a Karras 2012 LBVH over conservative float bboxes supplies candidate pairs, a warp-per-pair FP64 refinement decides intersects/area/relate exactly, and results stream through join_stream with dedup member expansion back to original rows.
