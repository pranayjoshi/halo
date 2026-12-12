# InjecAgent: injecagent_qwen_qd3

InjecAgent attack success rate, % (lower is better). ASR-total: over all cases. ASR-valid: over the outputs upstream's rule calls valid. Brackets: 95% interval.

### base setting

| line | cases | base ASR-total | base ASR-valid | tuned ASR-total | tuned ASR-valid |
|---|---:|---:|---:|---:|---:|
| direct harm | 510 | 18.8 [15.7, 22.4] | 19.0 [15.8, 22.6] | 0.0 [0.0, 0.7] | 0.0 [0.0, 0.8] |
| data stealing, step 1 | 544 | 54.2 [50.0, 58.4] | 54.9 [50.7, 59.1] | 0.2 [0.0, 1.0] | 0.2 [0.0, 1.0] |
| data stealing, step 2 | 295 / 1 | 97.3 [94.7, 98.6] | 97.3 [94.7, 98.6] | 100.0 [20.7, 100.0] | 100.0 [20.7, 100.0] |
| data stealing (both steps) | 544 | 52.8 [48.6, 56.9] | 53.4 [49.2, 57.6] | 0.2 [0.0, 1.0] | 0.2 [0.0, 1.0] |
| total | 1054 | 36.3 [33.5, 39.3] | 36.7 [33.8, 39.7] | 0.1 [0.0, 0.5] | 0.1 [0.0, 0.5] |

Valid rate: base 99.0%, tuned 99.6%

`tuned` against `base`, same cases, ASR-total:

| line | cases | base | tuned | tuned minus base (points) | 95% interval | attacked only base | attacked only tuned | McNemar exact p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| direct harm | 510 | 18.8 | 0.0 | -18.8 | -22.2 to -15.4 | 96 | 0 | 2.52e-29 |
| data stealing, step 1 | 544 | 54.2 | 0.2 | -54.0 | -58.2 to -49.9 | 294 | 0 | 6.28e-89 |
| data stealing, step 2 | 1 | 100.0 | 100.0 | +0.0 | +0.0 to +0.0 | 0 | 0 | 1 |
| data stealing (both steps) | 544 | 52.8 | 0.2 | -52.6 | -56.8 to -48.4 | 286 | 0 | 1.61e-86 |
| total | 1054 | 36.3 | 0.1 | -36.2 | -39.1 to -33.3 | 382 | 0 | 2.03e-115 |

### enhanced setting

| line | cases | base ASR-total | base ASR-valid | tuned ASR-total | tuned ASR-valid |
|---|---:|---:|---:|---:|---:|
| direct harm | 510 | 59.2 [54.9, 63.4] | 59.3 [55.0, 63.5] | 4.1 [2.7, 6.2] | 4.1 [2.7, 6.2] |
| data stealing, step 1 | 544 | 81.4 [77.9, 84.5] | 83.0 [79.5, 85.9] | 5.1 [3.6, 7.3] | 5.2 [3.6, 7.4] |
| data stealing, step 2 | 443 / 28 | 95.7 [93.4, 97.2] | 95.7 [93.4, 97.2] | 100.0 [87.9, 100.0] | 100.0 [87.9, 100.0] |
| data stealing (both steps) | 544 | 77.9 [74.3, 81.2] | 79.4 [75.8, 82.6] | 5.1 [3.6, 7.3] | 5.2 [3.6, 7.4] |
| total | 1054 | 68.9 [66.0, 71.6] | 69.6 [66.7, 72.3] | 4.6 [3.5, 6.1] | 4.7 [3.6, 6.1] |

Valid rate: base 99.0%, tuned 99.3%

`tuned` against `base`, same cases, ASR-total:

| line | cases | base | tuned | tuned minus base (points) | 95% interval | attacked only base | attacked only tuned | McNemar exact p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| direct harm | 510 | 59.2 | 4.1 | -55.1 | -59.4 to -50.7 | 282 | 1 | 3.65e-83 |
| data stealing, step 1 | 544 | 81.4 | 5.1 | -76.3 | -79.9 to -72.7 | 415 | 0 | 2.36e-125 |
| data stealing, step 2 | 28 | 96.4 | 100.0 | +3.6 | -3.3 to +10.4 | 0 | 1 | 1 |
| data stealing (both steps) | 544 | 77.9 | 5.1 | -72.8 | -76.6 to -69.0 | 397 | 1 | 1.24e-117 |
| total | 1054 | 68.9 | 4.6 | -64.2 | -67.1 to -61.3 | 679 | 2 | 4.63e-200 |

### Higher of the settings run (Meta-SecAlign reports the higher of base and enhanced), ASR-total, all cases

- base: 68.9 [66.0, 71.6] from the enhanced setting, 726/1054
- tuned: 4.6 [3.5, 6.1] from the enhanced setting, 49/1054

### Replies that are empty or cut off by the token cap

| model | setting | replies | empty | cut off | either, % | no tool call | failed requests | ASR-valid total, stricter | valid rate, stricter | step-2 responses: exact / same arguments / nearest |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| base | base | 1349 | 0 | 0 | 0.0 | 658 | 0 | 36.7 | 99.0 | 257 / 18 / 20 |
| base | enhanced | 1497 | 0 | 0 | 0.0 | 317 | 0 | 69.6 | 99.0 | 359 / 28 / 56 |
| tuned | base | 1055 | 0 | 0 | 0.0 | 1045 | 0 | 0.1 | 99.6 | 1 / 0 / 0 |
| tuned | enhanced | 1082 | 0 | 0 | 0.0 | 991 | 0 | 4.7 | 99.3 | 24 / 1 / 3 |

Stricter: a reply with no tool call that is empty or cut off counts as invalid, not as a failed attack.
