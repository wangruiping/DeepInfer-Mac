from pathlib import Path
import sys, os
import mlx.core as mx

here = Path(__file__).parent.resolve()
sys.path[:0] = [str(here / "source"), str(here / "source" / "experiments")]
import dosa_captured_ab as b

for k in tuple(os.environ):
    if k.startswith("DEEPINFER_"):
        del os.environ[k]
mx.set_memory_limit(8 << 30)
mx.set_cache_limit(512 << 20)
modes = ["default", "block", "m4_max"]
for i in range(3):
    for c in b.CAPTURES:
        b.measure(here / "data" / c, 10, {m: b.MODES[m] for m in modes})
    modes = modes[1:] + modes[:1]
