# Results

_Generated from `reports/*.json` (`make eval`, `make freshness`, `make loadtest`). Do not edit._

## Retrieval (random-exposure log)

20648 users with ≥1 positive; 7583 items; user state as of start of test window (train log only). 95% CI from 200 user-level bootstrap resamples.

| Model | recall@50 | recall@300 |
|---|---|---|
| two_tower | 0.0124 [0.0115, 0.0133] | 0.0720 [0.0698, 0.0745] |
| popularity | 0.0112 [0.0104, 0.0121] | 0.0583 [0.0567, 0.0600] |
| random (expected) | 0.0066 | 0.0396 |

## Ranking (random-exposure log)

1,066,814 rows. Base rates: click 0.176, long_view 0.085. NDCG relevance: is_click + long_view (graded 0-2), per user, users with >=1 positive. GAUC = per-user click AUC weighted by rows, ranked by each model's feed score. Serving ranker: `tower_affinity (λ=0.1)` (chosen by NDCG@10 on the held-out 10% of random-log users, disjoint from these rows).

| Model | auc_click | gauc_click | auc_long_view | logloss_click | logloss_long_view | ndcg@10 |
|---|---|---|---|---|---|---|
| popularity | 0.5396 [0.5378, 0.5414] | 0.5354 [0.5330, 0.5377] | 0.5680 [0.5659, 0.5702] | 0.6216 [0.6207, 0.6226] | 0.4349 [0.4334, 0.4363] | 0.3361 [0.3326, 0.3396] |
| two_tower | 0.5957 [0.5937, 0.5977] | 0.6203 [0.6182, 0.6221] | 0.6237 [0.6211, 0.6258] | n/a | n/a | 0.4278 [0.4244, 0.4309] |
| tower_affinity (λ=0.1) | 0.5995 [0.5975, 0.6015] | 0.6251 [0.6230, 0.6269] | 0.6271 [0.6246, 0.6293] | n/a | n/a | 0.4316 [0.4285, 0.4348] |
| lgbm_binary_blend | 0.6493 [0.6458, 0.6529] | 0.5573 [0.5549, 0.5593] | 0.6701 [0.6663, 0.6740] | 0.5866 [0.5826, 0.5900] | 0.4121 [0.4083, 0.4158] | 0.3659 [0.3625, 0.3697] |
| lgbm_lambdarank | 0.5090 [0.5060, 0.5118] | 0.5619 [0.5595, 0.5638] | 0.5327 [0.5290, 0.5360] | n/a | n/a | 0.3642 [0.3611, 0.3674] |

Mean predicted probability (calibration check): popularity: click 0.421, long_view 0.297; lgbm_binary_blend: click 0.407, long_view 0.284.

## Freshness: static vs daily retrain vs online updates

Freshness experiment (PRD §7): does updating the model online beat daily retraining? Test = 1,066,814 random-exposure rows; replay = 295,497 standard-log rows scored before being trained on (prequential).

| Arm | test gauc_click | test ndcg@10 | test auc_click | replay_prequential auc_click | notes |
|---|---|---|---|---|---|
| A0_static_frozen_state | 0.6196 [0.6177, 0.6215] | 0.4257 [0.4221, 0.4288] | 0.5890 [0.5866, 0.5914] | 0.5784 [0.5757, 0.5816] |  |
| A_static | 0.6216 [0.6198, 0.6232] | 0.4281 [0.4243, 0.4314] | 0.5959 [0.5939, 0.5980] | 0.5884 [0.5860, 0.5912] |  |
| B_daily_retrain | 0.6199 [0.6181, 0.6218] | 0.4271 [0.4239, 0.4307] | 0.5928 [0.5908, 0.5949] | 0.5923 [0.5894, 0.5952] | retrains=16, mean_retrain_s=27.2 |
| C_online_sparse_60min | 0.6101 [0.6080, 0.6120] | 0.4155 [0.4121, 0.4187] | 0.5885 [0.5864, 0.5908] | 0.5948 [0.5920, 0.5979] | updates=409, mean_examples_per_update=322.3, mean_touched_items=2383.1, total_update_s=8.4, interval_min=60, sparse_only=True, expiry_days=7.0, lr=0.01, wall_s=13.6 |
| C_online_sparse_15min | 0.6014 [0.5996, 0.6033] | 0.4066 [0.4029, 0.4097] | 0.5808 [0.5787, 0.5830] | 0.5915 [0.5889, 0.5946] | updates=1636, mean_examples_per_update=80.6, mean_touched_items=1162.8, total_update_s=26.9, interval_min=15, sparse_only=True, expiry_days=7.0, lr=0.01, wall_s=34.8 |
| C_online_sparse_360min | 0.6172 [0.6152, 0.6189] | 0.4232 [0.4197, 0.4264] | 0.5953 [0.5930, 0.5976] | 0.5967 [0.5939, 0.5999] | updates=69, mean_examples_per_update=1910.5, mean_touched_items=4484.7, total_update_s=5.6, interval_min=360, sparse_only=True, expiry_days=7.0, lr=0.01, wall_s=10.4 |
| C_online_sparse_60min_no_expiry | 0.6090 [0.6071, 0.6108] | 0.4163 [0.4129, 0.4196] | 0.5855 [0.5836, 0.5878] | 0.5934 [0.5909, 0.5964] | updates=409, mean_examples_per_update=322.3, mean_touched_items=2383.1, total_update_s=8.6, interval_min=60, sparse_only=True, expiry_days=None, lr=0.01, wall_s=13.6 |
| C_online_full_60min | 0.6119 [0.6096, 0.6134] | 0.4182 [0.4148, 0.4215] | 0.5777 [0.5753, 0.5800] | 0.5856 [0.5831, 0.5889] | updates=409, mean_examples_per_update=322.3, mean_touched_items=2383.1, total_update_s=11.8, interval_min=60, sparse_only=False, expiry_days=7.0, lr=0.001, wall_s=16.8 |

Paired differences on the same test users (95% CI):

| Comparison | Δ GAUC | Δ NDCG@10 | Δ AUC | GAUC verdict |
|---|---|---|---|---|
| C_online_sparse_60min - B_daily_retrain | -0.0098 [-0.0112, -0.0083] | -0.0116 [-0.0137, -0.0095] | -0.0043 [-0.0057, -0.0030] | worse |
| C_online_sparse_60min - A_static | -0.0115 [-0.0128, -0.0101] | -0.0126 [-0.0147, -0.0106] | -0.0074 [-0.0085, -0.0063] | worse |
| B_daily_retrain - A_static | -0.0017 [-0.0027, -0.0006] | -0.0010 [-0.0026, 0.0008] | -0.0031 [-0.0042, -0.0020] | worse |
| A_static - A0_static_frozen_state | 0.0020 [0.0016, 0.0025] | 0.0024 [0.0016, 0.0033] | 0.0069 [0.0057, 0.0084] | better |

![per-day AUC](freshness.png)

## Serving load test

32 concurrent simulated users, 60s, 1 uvicorn worker, memory bus, online trainer on. Apple M4 (10 logical CPUs), macOS-27.0.1-arm64-arm-64bit.

| Metric | Value |
|---|---|
| /recommend p50 / p95 / p99 (ms, client) | 3.97 / 11.23 / 37.02 |
| /events p50 / p95 / p99 (ms, client) | 2.98 / 10.09 / 20.58 |
| /recommend throughput (req/s) | 236.6 |
| errors | 0 |
| long view -> feed cites it (ms, p50 / p95) | 3.24 / 4.83 (20/20 trials) |
| events -> next hot-swapped model (s) | 4.83 |
