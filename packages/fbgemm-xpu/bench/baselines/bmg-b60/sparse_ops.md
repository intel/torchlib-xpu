# sparse_ops.csv

Timings of the XPU sparse operators written by `python -m fbgemm_xpu.bench.sparse_sweep --output /workspace/remote/memcoal-runs/step4-full/sparse_ops.csv`.
Columns: `family`, `direction`, `dtype`, `index_dtype`, `batch_size`, `num_segments`, `max_len`, `embedding_dim`, `total_lengths`, `time_us`, `bytes`, `gb_per_s`.

| Key | Value |
| --- | --- |
| command | python -m fbgemm_xpu.bench.sparse_sweep --output /workspace/remote/memcoal-runs/step4-full/sparse_ops.csv |
| date_utc | 2026-12-15T23:18:37+00:00 |
| device | Intel(R) Arc(TM) Pro B60 Graphics |
| driver | 1.17.39395+13 |
| ze_affinity_mask | 0 |
| torch | 2.15.0+xpu |
| fbgemm_gpu | 1.10.0 |
| fbgemm_xpu | 0.10.0 |
| timing | median of XPU event times, 2 warm-ups, 36 MB cache flush (2x last-level cache, written, then a second buffer read so the cache is left clean) per iteration, then a torch.xpu._sleep spin sized from the fastest warm-up so the GPU does not wait for the host in the timed window |
| workloads | asynchronous_complete_cumsum_2d: num_vecs=2048, num_entries_per_vec=1024; expand_into_jagged_permute: world_size=128, num_tables=10, min_len=10000, max_len=20000; asynchronous_complete_cumsum: world_size=128, num_tables=10, min_len=10000, max_len=20000; permute_1d_sparse_data: num_segments=100, max_len=10000, emb_dim=256; permute_2d_sparse_data: num_segments=40, batch_size=32, max_len=2000, emb_dim=256; block_bucketize_sparse_features: row_size=2560000, batch_size=2048, indices_num=300000, lengths_num=300000, bucket_num=16; block_bucketize_sparse_features_inference: row_size=2560000, batch_size=2048, indices_num=300000, lengths_num=300000, bucket_num=16; reorder_batched_ad_lengths: batch_size=8192, table_size=20, length=50, num_ads=100; reorder_batched_ad_indices: batch_size=8192, table_size=20, length=50, num_ads=100; reorder_batched_ad_indices_skew: batch_size=2, table_size=14, num_ads=1, total_indices=234500, hot_tables=2, hot_fraction=0.992; jagged_index_select_2d: max_seq_length=500, batch_size=4096, num_cols=256, num_jagged_tensor_rows=4096, num_zero_padding=1024; bounds_check_indices: num_tables=20, batch_size=2048, mean_len=20, rows=1000000 |
| smoke | False |
| cpu_check | FBGEMM's CPU kernel for the same operator; integer outputs equal, float outputs within assert_close's default tolerances |
| families | asynchronous_complete_cumsum_2d,expand_into_jagged_permute,asynchronous_complete_cumsum,permute_1d_sparse_data,permute_2d_sparse_data,block_bucketize_sparse_features,block_bucketize_sparse_features_inference,reorder_batched_ad_lengths,reorder_batched_ad_indices,reorder_batched_ad_indices_skew,jagged_index_select_2d,bounds_check_indices |
| iters | 100 |
| seed | 0 |
