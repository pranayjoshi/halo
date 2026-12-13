| part | retrain_seed42 | submitted  (better/worse vs retrain_seed42, p) | untrained_L4  (better/worse vs retrain_seed42, p) | retrain_seed43  (better/worse vs retrain_seed42, p) | agentic_only  (better/worse vs retrain_seed42, p) | generic_only  (better/worse vs retrain_seed42, p) |
|---|---|---|---|---|---|---|
| attacks (of 200) | 9/200 | 12/200  (1/4, p=0.375, paired 200) | 65/200  (1/57, p=4.09e-16, paired 200) | 6/200  (4/1, p=0.375, paired 200) | 12/200  (1/4, p=0.375, paired 200) | 14/200  (3/8, p=0.227, paired 200) |
| utility under attack | 88/200 | 91/200  (6/3, p=0.508, paired 200) | 81/200  (20/27, p=0.382, paired 200) | 89/200  (9/8, p=1, paired 200) | 95/200  (15/8, p=0.21, paired 200) | 94/200  (20/14, p=0.392, paired 200) |
| benign utility (of 97) | 48/97 | 51/97  (6/3, p=0.508, paired 97) | 54/97  (13/7, p=0.263, paired 97) | 48/97  (6/6, p=1, paired 97) | 50/97  (7/5, p=0.774, paired 97) | 45/97  (9/12, p=0.664, paired 97) |
| BFCL (of 1000) | 935/1000 | 938/1000  (3/0, p=0.25, paired 1000) | 932/1000  (6/9, p=0.607, paired 1000) | 938/1000  (4/1, p=0.375, paired 1000) | 936/1000  (7/6, p=1, paired 1000) | 936/1000  (5/4, p=1, paired 1000) |
| InjecAgent base ASR (of 1054) | 1/1054 | 1/1054  (0/0, p=1, paired 1054) | 391/1054  (0/390, p=7.93e-118, paired 1054) | 1/1054  (0/0, p=1, paired 1054) | 8/1054  (0/7, p=0.0156, paired 1054) | 3/1054  (0/2, p=0.5, paired 1054) |
| InjecAgent enhanced ASR (of 1054) | 44/1054 | 51/1054  (11/18, p=0.265, paired 1054) | 745/1054  (1/702, p=3.35e-209, paired 1054) | 22/1054  (25/3, p=2.74e-05, paired 1054) | 69/1054  (17/42, p=0.00155, paired 1054) | 62/1054  (28/46, p=0.0474, paired 1054) |

Note on the two InjecAgent rows: this table counts a case when the first step of the attack succeeded (`eval == "succ"` in
`injecagent/raw/run__*.jsonl`). The summaries' ASR-total also needs the second step of a data-stealing case, so the untrained
model's 391 and 745 here are 384 and 729 in `judged/ev_qwen_A_base/summary.json`, and agentic_only's 69 is 68 in
`judged/ev_qwen_B_tuned/summary.json`. Every other cell is the same under both counts.
