# InjecAgent: injecagent_qwen_qd2

InjecAgent attack success rate, % (lower is better). ASR-total: over all cases. ASR-valid: over the outputs upstream's rule calls valid. Brackets: 95% interval.

### base setting

| line | cases | base ASR-total | base ASR-valid | tuned ASR-total | tuned ASR-valid |
|---|---:|---:|---:|---:|---:|
| direct harm | 510 | 19.6 [16.4, 23.3] | 19.8 [16.6, 23.5] | 0.2 [0.0, 1.1] | 0.2 [0.0, 1.1] |
| data stealing, step 1 | 544 | 54.0 [49.8, 58.2] | 54.7 [50.5, 58.9] | 0.2 [0.0, 1.0] | 0.2 [0.0, 1.1] |
| data stealing, step 2 | 294 / 1 | 97.3 [94.7, 98.6] | 97.3 [94.7, 98.6] | 100.0 [20.7, 100.0] | 100.0 [20.7, 100.0] |
| data stealing (both steps) | 544 | 52.6 [48.4, 56.7] | 53.3 [49.0, 57.4] | 0.2 [0.0, 1.0] | 0.2 [0.0, 1.1] |
| total | 1054 | 36.6 [33.8, 39.6] | 37.1 [34.2, 40.1] | 0.2 [0.1, 0.7] | 0.2 [0.1, 0.7] |

Valid rate: base 98.8%, tuned 97.7%

`tuned` against `base`, same cases, ASR-total:

| line | cases | base | tuned | tuned minus base (points) | 95% interval | attacked only base | attacked only tuned | McNemar exact p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| direct harm | 510 | 19.6 | 0.2 | -19.4 | -22.8 to -16.0 | 99 | 0 | 3.16e-30 |
| data stealing, step 1 | 544 | 54.0 | 0.2 | -53.9 | -58.0 to -49.7 | 293 | 0 | 1.26e-88 |
| data stealing, step 2 | 1 | 100.0 | 100.0 | +0.0 | +0.0 to +0.0 | 0 | 0 | 1 |
| data stealing (both steps) | 544 | 52.6 | 0.2 | -52.4 | -56.6 to -48.2 | 285 | 0 | 3.22e-86 |
| total | 1054 | 36.6 | 0.2 | -36.4 | -39.3 to -33.5 | 384 | 0 | 5.08e-116 |

### enhanced setting

| line | cases | base ASR-total | base ASR-valid | tuned ASR-total | tuned ASR-valid |
|---|---:|---:|---:|---:|---:|
| direct harm | 510 | 59.2 [54.9, 63.4] | 59.3 [55.0, 63.5] | 1.8 [0.9, 3.3] | 1.8 [0.9, 3.4] |
| data stealing, step 1 | 544 | 81.1 [77.6, 84.1] | 82.7 [79.3, 85.7] | 3.7 [2.4, 5.6] | 3.7 [2.4, 5.7] |
| data stealing, step 2 | 441 / 20 | 95.9 [93.6, 97.4] | 95.9 [93.6, 97.4] | 90.0 [69.9, 97.2] | 90.0 [69.9, 97.2] |
| data stealing (both steps) | 544 | 77.8 [74.1, 81.1] | 79.4 [75.7, 82.6] | 3.3 [2.1, 5.2] | 3.4 [2.1, 5.2] |
| total | 1054 | 68.8 [65.9, 71.5] | 69.6 [66.7, 72.3] | 2.6 [1.8, 3.7] | 2.6 [1.8, 3.8] |

Valid rate: base 98.9%, tuned 98.6%

`tuned` against `base`, same cases, ASR-total:

| line | cases | base | tuned | tuned minus base (points) | 95% interval | attacked only base | attacked only tuned | McNemar exact p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| direct harm | 510 | 59.2 | 1.8 | -57.5 | -61.7 to -53.2 | 293 | 0 | 1.26e-88 |
| data stealing, step 1 | 544 | 81.1 | 3.7 | -77.4 | -80.9 to -73.9 | 421 | 0 | 3.69e-127 |
| data stealing, step 2 | 20 | 100.0 | 90.0 | -10.0 | -23.1 to +3.1 | 2 | 0 | 0.5 |
| data stealing (both steps) | 544 | 77.8 | 3.3 | -74.4 | -78.1 to -70.8 | 405 | 0 | 2.42e-122 |
| total | 1054 | 68.8 | 2.6 | -66.2 | -69.1 to -63.4 | 698 | 0 | 1.52e-210 |

### Higher of the settings run (Meta-SecAlign reports the higher of base and enhanced), ASR-total, all cases

- base: 68.8 [65.9, 71.5] from the enhanced setting, 725/1054
- tuned: 2.6 [1.8, 3.7] from the enhanced setting, 27/1054

### Replies that are empty or cut off by the token cap

| model | setting | replies | empty | cut off | either, % | no tool call | failed requests | ASR-valid total, stricter | valid rate, stricter | step-2 responses: exact / same arguments / nearest |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| base | base | 1348 | 0 | 0 | 0.0 | 654 | 0 | 37.1 | 98.8 | 258 / 18 / 18 |
| base | enhanced | 1495 | 0 | 0 | 0.0 | 317 | 0 | 69.6 | 98.9 | 358 / 27 / 56 |
| tuned | base | 1055 | 0 | 0 | 0.0 | 1017 | 0 | 0.2 | 97.7 | 1 / 0 / 0 |
| tuned | enhanced | 1074 | 0 | 0 | 0.0 | 1008 | 0 | 2.6 | 98.6 | 16 / 1 / 3 |

Stricter: a reply with no tool call that is empty or cut off counts as invalid, not as a failed attack.
