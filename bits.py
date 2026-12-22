from pathlib import Path
import sys

sys.path.insert(0, str(Path("source").resolve()))
sys.path.insert(0, str(Path("source/experiments").resolve()))
import dosa_captured_ab as b
import mlx.core as mx
import numpy as np
import json

mx.set_memory_limit(8 << 30)
mx.set_cache_limit(512 << 20)
ix = b.ix
for i in (1, 2, 4):
    path = Path("data") / b.CAPTURES[i]
    with np.load(path, allow_pickle=False) as f:
        q, w, k = [mx.array(f[key]).view(mx.bfloat16) for key in ("q", "w", "keys")]
        v = mx.array(f["visible"], mx.int32)
    got = ix._m4_max_dense_scores(q, w, k, v)
    ref = ix._dense_block_scores(q, w, k, v)
    mx.eval(got, ref)
    diff = int(mx.sum(got.view(mx.uint16) != ref.view(mx.uint16)).item())
    raw = ix._dense_slc_scores(q, w, k)
    raw = mx.where(
        mx.arange(len(k))[None, :] < v[:, None], raw, mx.array(-mx.inf, mx.bfloat16)
    )
    diff2 = int(mx.sum(got.view(mx.uint16) != raw.view(mx.uint16)).item())
    print(
        json.dumps(
            dict(
                capture=path.name,
                num_scores=got.size,
                block_bit_differences=diff,
                tiled_bit_differences=diff2,
            )
        ),
        flush=True,
    )
    del got, raw, ref, q, w, k, v
    mx.clear_cache()
