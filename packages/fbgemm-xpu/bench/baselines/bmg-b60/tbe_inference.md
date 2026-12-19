# tbe_inference.csv

Timings of the INT4 and INT8 embedding lookup on XPU written by `python -m fbgemm_xpu.bench.tbe_inference --output /workspace/remote/memcoal-runs/step4-full/tbe_inference.csv`.
Columns: `family`, `bits`, `output_dtype`, `index_dtype`, `num_tables`, `batch_size`, `mean_len`, `embedding_dim`, `rows`, `total_lengths`, `time_us`, `bytes`, `gb_per_s`.

| Key | Value |
| --- | --- |
| command | python -m fbgemm_xpu.bench.tbe_inference --output /workspace/remote/memcoal-runs/step4-full/tbe_inference.csv |
| date_utc | 2026-12-15T23:25:48+00:00 |
| device | Intel(R) Arc(TM) Pro B60 Graphics |
| driver | 1.17.39395+13 |
| ze_affinity_mask | 0 |
| torch | 2.15.0+xpu |
| fbgemm_gpu | 1.10.0 |
| fbgemm_xpu | 0.10.0 |
| timing | median of XPU event times, 2 warm-ups, 36 MB cache flush (2x last-level cache, written, then a second buffer read so the cache is left clean) per iteration, then a torch.xpu._sleep spin sized from the fastest warm-up so the GPU does not wait for the host in the timed window |
| cases | 4bit D=32 T=8 B=512 L~32 rows=50000; 4bit D=128 T=8 B=512 L~32 rows=50000; 4bit D=512 T=8 B=512 L~32 rows=50000; 8bit D=32 T=8 B=512 L~32 rows=50000; 8bit D=128 T=8 B=512 L~32 rows=50000; 8bit D=512 T=8 B=512 L~32 rows=50000; mixed48bit D=128 T=8 B=512 L~32 rows=50000; 4bit D=128 T=1 B=512 L~32 rows=50000; 4bit D=128 T=32 B=512 L~32 rows=50000; 8bit D=128 T=1 B=512 L~32 rows=50000; 8bit D=128 T=32 B=512 L~32 rows=50000; 4bit D=128 T=8 B=1 L~64 rows=50000; 4bit D=128 T=8 B=4096 L~32 rows=50000; 8bit D=128 T=8 B=1 L~64 rows=50000; 8bit D=128 T=8 B=4096 L~32 rows=50000; 8bit D=128 T=8 B=512 L~32 rows=50000; 8bit D=128 T=8 B=512 L~32 rows=50000 |
| smoke | False |
| cpu_check | FBGEMM's CPU kernel for the same operator; float32 outputs within rtol 1e-5, float16 within rtol 1e-2 |
| iters | 100 |
| seed | 0 |
