## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category: tokenization
- Reference row: custom rejection-stage benchmark
- Best-use tracks: none
- Team lead: @davidghatley
- Branch of the public fork: halo-opt-nemotron

## What changed and why

Halo checks each tokenized raw-text row for nonempty IDs and a visible token. Materializing two Python lists per row costs time. The patch evaluates the same predicate in Arrow batches and keeps the scalar path for other schemas and custom formats.

## Result

Single process, 4358 input rows, 2891 retained, 512-token cap, blank lines mapped to rejection sentinels. One warmup per side, six alternating pairs. Input rows divided by median filter seconds. Datasets 5.0.1, PyArrow 24.0.0, tokenizers 0.23.1, huggingface_hub 1.33.0.

| Local rows/s | Base | Arrow |
|---|---:|---:|
| Halo dependencies | 35124.0053893069 | 806250.0533466877 |
| Alternate dependencies | 231131.1336662286 | 754496.187382875 |

## How to reproduce

From the submitted full clone, run the following command. It reads the baseline from Git and measures both versions in one process.

```bash
python competition/filter_bench.py opt-nemotron
```

## Limits

Local CPU microbenchmark on an RTX 3060 host. No eligible GPU host was available. Excludes encoding, distributed coordination, caching and training. No end-to-end speedup claimed.

## Acknowledgment

- Rules read and accepted by: @davidghatley, 2026-12-14
