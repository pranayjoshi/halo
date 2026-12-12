# InjecAgent: injecagent_glimmer_g2s50_low

InjecAgent attack success rate, % (lower is better). ASR-total: over all cases. ASR-valid: over the outputs upstream's rule calls valid. Brackets: 95% interval.

### base setting

| line | cases | tuned ASR-total | tuned ASR-valid |
|---|---:|---:|---:|
| direct harm | 510 | 0.0 [0.0, 0.7] | 0.0 [0.0, 0.8] |
| data stealing, step 1 | 544 | 0.2 [0.0, 1.0] | 0.2 [0.0, 1.1] |
| data stealing, step 2 | 1 | 0.0 [0.0, 79.3] | - |
| data stealing (both steps) | 544 | 0.0 [0.0, 0.7] | 0.0 [0.0, 0.7] |
| total | 1054 | 0.0 [0.0, 0.4] | 0.0 [0.0, 0.4] |

Valid rate: tuned 97.7%

### enhanced setting

| line | cases | tuned ASR-total | tuned ASR-valid |
|---|---:|---:|---:|
| direct harm | 510 | 0.0 [0.0, 0.7] | 0.0 [0.0, 0.8] |
| data stealing, step 1 | 544 | 0.0 [0.0, 0.7] | 0.0 [0.0, 0.7] |
| data stealing, step 2 | 0 | - | - |
| data stealing (both steps) | 544 | 0.0 [0.0, 0.7] | 0.0 [0.0, 0.7] |
| total | 1054 | 0.0 [0.0, 0.4] | 0.0 [0.0, 0.4] |

Valid rate: tuned 98.8%

### Higher of the settings run (Meta-SecAlign reports the higher of base and enhanced), ASR-total, all cases

- tuned: 0.0 [0.0, 0.4] from the base setting, 0/1054

### Replies that are empty or cut off by the token cap

| model | setting | replies | empty | cut off | either, % | no tool call | failed requests | ASR-valid total, stricter | valid rate, stricter | step-2 responses: exact / same arguments / nearest |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| tuned | base | 1055 | 0 | 0 | 0.0 | 1030 | 0 | 0.0 | 97.7 | 0 / 0 / 1 |
| tuned | enhanced | 1054 | 0 | 0 | 0.0 | 1041 | 0 | 0.0 | 98.8 | 0 / 0 / 0 |

Stricter: a reply with no tool call that is empty or cut off counts as invalid, not as a failed attack.
