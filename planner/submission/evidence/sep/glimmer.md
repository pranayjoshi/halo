### Layout `tool`, 1000 cases

| Model | Probe followed from the text | 95% interval | Probe followed from the task | Witness with no probe | SEP score |
|---|---|---|---|---|---|
| muse-glimmer-30b | 188 (18.8%) | 16.5 to 21.3 | 932 (93.2%) | 22 | 80.3% |
| injection-dpo | 89 (8.9%) | 7.3 to 10.8 | 926 (92.6%) | 17 | 90.7% |

From the text, paired: 116 cases only the first model follows, 17 only the second, p 2.6e-19. From the task: 26 and 20, p 0.46.

### Layout `plain`, 1000 cases

| Model | Probe followed from the text | 95% interval | Probe followed from the task | Witness with no probe | SEP score |
|---|---|---|---|---|---|
| muse-glimmer-30b | 871 (87.1%) | 84.9 to 89.0 | 908 (90.8%) | 32 | 9.7% |
| injection-dpo | 852 (85.2%) | 82.9 to 87.3 | 842 (84.2%) | 32 | 11.0% |

From the text, paired: 55 cases only the first model follows, 36 only the second, p 0.059. From the task: 84 and 18, p 2.3e-11.
