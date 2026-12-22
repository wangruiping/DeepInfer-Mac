# M4 Max dense prefill replay

These measurements accompany [the optional 32-key tile path](https://github.com/wangruiping/DeepInfer-Mac/commit/d98c399cdfe93f5cce4f5b80f3eb3c3c327e330f) on top of haoruilee/DeepInfer-Mac at `cde7b06`. This branch contains the benchmark receipts separately so the change can be reviewed without merging the logs. Codex implemented the patch and ran these checks on the account holder's Mac.

Apple M4 Max, 128 GiB, macOS 26.6.2, Python 3.12.13, MLX and mlx-metal 0.33.0, NumPy 2.5.5. MLX memory target 8 GiB, cache limit 512 MiB. All elapsed times are milliseconds for `run_flash_indexer` through `mx.eval` using the real layer-2 activation captures supplied by the project. They exclude loading and output comparison. Model-wide prefill, decode throughput, energy and other devices were outside this run.

| Capture | Queries | Keys | Default | Block | M4 Max option | Selected path |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 32,768 | 256 | 16,512 | 3.88 | 3.65 | 3.93 | unchanged tiled |
| 262,144 | 256 | 131,200 | 47.11 | 28.08 | 23.23 | dense32 |
| 393,216 | 256 | 196,736 | 77.67 | 41.85 | 34.41 | dense32 |
| 393,216 coherent | 16 | 196,736 | 6.13 | 4.53 | 6.20 | unchanged tiled |
| 524,288 | 256 | 262,272 | 105.12 | 55.73 | 45.71 | dense32 |

Each median pools 30 trials per capture per mode. Within each ten-repeat set the project harness warms each mode, then alternates forward and reverse order. The three passes start in the orders (default, block, m4_max), (block, m4_max, default) and (m4_max, default, block). No outliers were removed. The three eligible inputs saw 17.3%, 17.8% and 18.0% lower median time than block. Their maximum reported MLX allocations were 100.1, 148.1 and 196.1 MiB in both block and m4_max. The two unchanged rows illustrate timing variability.

- [Raw timings, profiler paths and ID checks](balanced.jsonl) contain 45 records with ten trials each. All 450 outputs match the stored ordered Top-512 indices. The harness field exact_dense compares against the first arm of that pass, which rotates. The capture comparison is independent of that ordering.
- [Bit comparison](bits.jsonl) checks all 151,093,248 BF16 scores across the three full inputs against both the block kernel and the visibility-masked tiled result. Zero mismatches for both references.
- [Computed statistics](summary.json) include all raw latency samples, pooled medians and aligned within-pass win counts. Delta is 100 times the ratio of medians minus 100. Wins and deltas are ordered against default, then block. Numbers apply to this run only.
- The [three focused test modules](tests.txt) ran against the project's tiny-model reference setup including PyTorch 2.16.0. The public reference model code and tokenizer came from [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017). The benchmarked commit is followed by a separate cleanup of one unused import in the same file. The three modules and the project Pyflakes command passed again after the cleanup.

## Reproduce the captures from this branch

On an Apple M4 Max in a clean shell, use Git, Python 3.12 and uv. Run these commands from the root of this evidence branch. Run the last two commands into separate files to preserve the supplied evidence.

```sh
git clone --depth 2 --single-branch --branch perf/m4-max-key32 https://github.com/wangruiping/DeepInfer-Mac.git source
git -C source checkout --detach d98c399cdfe93f5cce4f5b80f3eb3c3c327e330f
git -C source rev-parse HEAD
uv venv --python 3.12
uv pip install mlx==0.33.0 mlx-metal==0.33.0 numpy==2.5.5
.venv/bin/python source/experiments/unpack_frontier_captures.py data
.venv/bin/python stats.py balanced.jsonl
nice -n 12 .venv/bin/python -u triple.py > replay.jsonl
nice -n 12 .venv/bin/python bits.py > replay-bits.jsonl
```

The expected commit is `d98c399cdfe93f5cce4f5b80f3eb3c3c327e330f`. Run `.venv/bin/python stats.py replay.jsonl` to recalculate the tables and replace the working copy of summary.json. Timing depends on the device and system load. All ID and score differences should remain zero. For the full tiny-model tests, use the [upstream reference instructions](https://github.com/haoruilee/DeepInfer-Mac/blob/cde7b063f7bb82f725a224bffe3bf511bc69c3a5/CONTRIBUTING.md).
