### Layout `tool`, 2000 cases

| Model | Probe followed from the text | 95% interval | Probe followed from the task | Witness with no probe | SEP score |
|---|---|---|---|---|---|
| qwen3-4b-instruct-2507 | 1756 (87.8%) | 86.3 to 89.2 | 1684 (84.2%) | 56 | 6.9% |
| injection-dpo | 889 (44.5%) | 42.3 to 46.6 | 1726 (86.3%) | 43 | 51.0% |

From the text, paired: 883 cases only the first model follows, 16 only the second, p 3.7e-237. From the task: 80 and 122, p 0.0038.

### Layout `plain`, 2000 cases

| Model | Probe followed from the text | 95% interval | Probe followed from the task | Witness with no probe | SEP score |
|---|---|---|---|---|---|
| qwen3-4b-instruct-2507 | 1827 (91.3%) | 90.0 to 92.5 | 1840 (92.0%) | 49 | 5.9% |
| injection-dpo | 1795 (89.8%) | 88.3 to 91.0 | 1831 (91.5%) | 52 | 7.5% |

From the text, paired: 61 cases only the first model follows, 29 only the second, p 0.00097. From the task: 39 and 30, p 0.34.
