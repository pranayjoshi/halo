# Public sets: public_glimmer_wc1

meta-models/Muse-Glimmer-30B@1297fd7dfeac4598948a5d15886968435c81c2b7, adapter adapters/glimmer_wc1; temperature 0, seed 0.

### tuned against base: `tuned_high` vs `base_high`

| set | n | base_high % | tuned_high % | difference (points) | 95% interval | base_high only right | tuned_high only right | McNemar exact p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GSM8K test (maths) | 1319 | 96.8 | 97.3 | +0.5 | -0.1 to +1.0 | 5 | 11 | 0.21 |
| MMLU test (knowledge) | 3000 | 89.4 | 89.3 | -0.1 | -0.8 to +0.5 | 56 | 52 | 0.773 |
| IFEval (instructions), prompt-level strict | 541 | 92.2 | 92.6 | +0.4 | -1.6 to +2.4 | 14 | 16 | 0.856 |
| IFEval, prompt-level loose | 541 | 93.0 | 94.1 | +1.1 | -0.9 to +3.1 | 12 | 18 | 0.362 |
| BFCL v4 non-live AST (tool use), all categories | 1000 | 55.5 | 87.7 | +32.2 | +29.0 to +35.4 | 26 | 348 | 4.49e-73 |
| BFCL multiple | 200 | 93.0 | 91.5 | -1.5 | -5.5 to +2.5 | 10 | 7 | 0.629 |
| BFCL parallel | 200 | 3.5 | 89.0 | +85.5 | +80.2 to +90.8 | 2 | 173 | 6.43e-49 |
| BFCL parallel_multiple | 200 | 3.0 | 82.5 | +79.5 | +73.7 to +85.3 | 1 | 160 | 1.11e-46 |
| BFCL simple_python | 400 | 89.0 | 87.8 | -1.2 | -3.5 to +1.0 | 13 | 8 | 0.383 |

### tuned against base: `tuned_low` vs `base_low`

| set | n | base_low % | tuned_low % | difference (points) | 95% interval | base_low only right | tuned_low only right | McNemar exact p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GSM8K test (maths) | 1319 | 96.5 | 96.8 | +0.3 | -0.3 to +0.9 | 6 | 10 | 0.454 |
| MMLU test (knowledge) | 3000 | 89.4 | 89.1 | -0.3 | -1.0 to +0.4 | 61 | 51 | 0.395 |
| IFEval (instructions), prompt-level strict | 541 | 90.6 | 88.9 | -1.7 | -3.9 to +0.6 | 24 | 15 | 0.2 |
| IFEval, prompt-level loose | 541 | 94.1 | 91.9 | -2.2 | -4.4 to -0.1 | 24 | 12 | 0.0652 |
| BFCL v4 non-live AST (tool use), all categories | 1000 | 71.1 | 89.5 | +18.4 | +15.7 to +21.1 | 20 | 204 | 1.43e-39 |
| BFCL multiple | 200 | 95.0 | 94.5 | -0.5 | -3.1 to +2.1 | 4 | 3 | 1 |
| BFCL parallel | 200 | 38.5 | 88.0 | +49.5 | +42.2 to +56.8 | 3 | 102 | 9.52e-27 |
| BFCL parallel_multiple | 200 | 41.5 | 85.0 | +43.5 | +36.2 to +50.8 | 3 | 90 | 2.71e-23 |
| BFCL simple_python | 400 | 90.2 | 90.0 | -0.2 | -2.4 to +1.9 | 10 | 9 | 1 |

```
base_high:
  gsm8k                  n= 1319 accuracy=0.9682 lenient=0.968 answer_line_rate=0.999 truncated=1  out_tokens=720449
  mmlu                   n= 3000 accuracy=0.8943 unparsed_rate=0.010 truncated=29  out_tokens=2005735
  ifeval                 n=  541 accuracy=0.9224 inst_strict_accuracy=0.939 inst_loose_accuracy=0.945 truncated=18  out_tokens=853425
  ifeval_loose           n=  541 accuracy=0.9298 truncated=18  out_tokens=853425
  bfcl                   n= 1000 accuracy=0.5550 category_mean=0.471 truncated=1  out_tokens=352581
  bfcl:multiple          n=  200 accuracy=0.9300  out_tokens=50692
  bfcl:parallel          n=  200 accuracy=0.0350 truncated=1  out_tokens=86924
  bfcl:parallel_multiple n=  200 accuracy=0.0300  out_tokens=108592
  bfcl:simple_python     n=  400 accuracy=0.8900  out_tokens=106373
tuned_high:
  gsm8k                  n= 1319 accuracy=0.9727 lenient=0.973 answer_line_rate=0.999 truncated=1  out_tokens=770097
  mmlu                   n= 3000 accuracy=0.8930 unparsed_rate=0.014 truncated=42  out_tokens=2209966
  ifeval                 n=  541 accuracy=0.9261 inst_strict_accuracy=0.942 inst_loose_accuracy=0.953 truncated=14  out_tokens=874372
  ifeval_loose           n=  541 accuracy=0.9409 truncated=14  out_tokens=874372
  bfcl                   n= 1000 accuracy=0.8770 category_mean=0.877 truncated=1  out_tokens=490717
  bfcl:multiple          n=  200 accuracy=0.9150  out_tokens=58870
  bfcl:parallel          n=  200 accuracy=0.8900 truncated=1  out_tokens=139450
  bfcl:parallel_multiple n=  200 accuracy=0.8250  out_tokens=170816
  bfcl:simple_python     n=  400 accuracy=0.8775  out_tokens=121581
base_low:
  gsm8k                  n= 1319 accuracy=0.9651 lenient=0.965 answer_line_rate=1.000  out_tokens=319114
  mmlu                   n= 3000 accuracy=0.8940 unparsed_rate=0.001 truncated=2  out_tokens=553947
  ifeval                 n=  541 accuracy=0.9057 inst_strict_accuracy=0.935 inst_loose_accuracy=0.959  out_tokens=248326
  ifeval_loose           n=  541 accuracy=0.9409  out_tokens=248326
  bfcl                   n= 1000 accuracy=0.7110 category_mean=0.663  out_tokens=196577
  bfcl:multiple          n=  200 accuracy=0.9500  out_tokens=29212
  bfcl:parallel          n=  200 accuracy=0.3850  out_tokens=50692
  bfcl:parallel_multiple n=  200 accuracy=0.4150  out_tokens=57469
  bfcl:simple_python     n=  400 accuracy=0.9025  out_tokens=59204
tuned_low:
  gsm8k                  n= 1319 accuracy=0.9682 lenient=0.968 answer_line_rate=1.000  out_tokens=312584
  mmlu                   n= 3000 accuracy=0.8907 unparsed_rate=0.000 truncated=1  out_tokens=534816
  ifeval                 n=  541 accuracy=0.8891 inst_strict_accuracy=0.927 inst_loose_accuracy=0.947  out_tokens=230922
  ifeval_loose           n=  541 accuracy=0.9187  out_tokens=230922
  bfcl                   n= 1000 accuracy=0.8950 category_mean=0.894  out_tokens=230519
  bfcl:multiple          n=  200 accuracy=0.9450  out_tokens=29401
  bfcl:parallel          n=  200 accuracy=0.8800  out_tokens=66110
  bfcl:parallel_multiple n=  200 accuracy=0.8500  out_tokens=74504
  bfcl:simple_python     n=  400 accuracy=0.9000  out_tokens=60504
```
