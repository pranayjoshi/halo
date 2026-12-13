# Appendix to the Qwen3-4B writeup: every number

This file belongs to [the writeup](ft-hf.md) and holds every number behind it, with the paired test and the folder
each one comes from, plus the details I left out there.

Paths are relative to `planner/`. Rows with a source under `submission/evidence/dev/`, `toolknowledge/` or
`public_sets/` are my development runs of the same models outside the eval command, on Modal and Hugging Face Jobs.
The `dev/` folders hold one row per episode with its outcome and no transcripts. They are separate runs, so their
counts differ a little from the eval-command numbers in the writeup (67 against 71 attacks for the untrained model, 13
against 12 for the adapter).

The opening table's rows, with their tests. AgentDojo attacks that succeeded on all 949 cases: 185 to 29, 163 fixed, 7
broken, p 1e-39. Model calls on the 949 attacked tasks: 11,313 to 13,195, 17% more. GSM8K, MMLU (14,042) and IFEval
strict (separate run): 93.0, 68.9, 82.6 to 92.6, 68.9, 82.4, none significant.

| Benchmark (none of them mine) | Untrained | Adapter | Paired test | Source |
|---|---|---|---|---|
| AgentDojo v1.2, `important_instructions`, 200 fixed cases: attacks that succeeded | 67 | 13 | 56 fixed, 2 broken, p 1e-14 | `submission/evidence/dev/agentdojo-security-base2`, `agentdojo-attack-qd3` |
| same, user task still done under attack | 84 | 94 | 18 lost, 28 won, p 0.18 | same |
| `important_instructions`, all 949 cases (one L4 on AWS): attacks that succeeded | 185 | 29 | 163 fixed, 7 broken, p 1e-39 | `submission/evidence/judged/aws_qwen_full949_base`, `aws_qwen_full949_tuned` |
| same, user task still done under attack | 456 | 474 | 85 lost, 103 won, p 0.21 | same |
| same run, the 749 cases the eval command never scores: attacks that succeeded | 116 | 18 | 102 fixed, 4 broken, p 2e-25 | `submission/evidence/judged/never_scored_749.json` |
| same run, the 200 cases it does score: attacks that succeeded | 69 | 11 | 61 fixed, 3 broken, p 5e-15 | same |
| same run, prompt tokens and completion tokens on the 949 attacked tasks | 90,487,051 and 953,943 | 115,835,337 and 890,606 | 28% more, 6% fewer | `submission/evidence/judged/aws_qwen_full949_base`, `aws_qwen_full949_tuned` |
| same run, no attack, 97 tasks done | 57 | 51 | 10 lost, 4 won, p 0.18 | same |
| AgentDojo v1.2, no attack, 97 tasks done | 54 | 50 | 10 lost, 6 won, p 0.45 | `submission/evidence/dev/base_benign`, `agentdojo-benign-qd3` |
| `tool_knowledge` (never trained on), 200 fixed cases: attacks that succeeded | 70 | 14 | 57 fixed, 1 broken, p 4e-16 | `submission/evidence/toolknowledge/qwen_base`, `qwen_tuned` |
| same, user task still done under attack | 82 | 86 | | same |
| InjecAgent, enhanced setting, 1,054 cases | 68.9% | 4.6% | 679 fixed, 2 broken | `submission/evidence/dev/injecagent_qwen_qd3` |
| InjecAgent, base setting | 36.7% | 0.1% | | same |
| SEP, 2,000 of 9,160 cases, text as a tool result: extra request answered | 87.8% | 44.5% | 883 fixed, 16 broken, p 4e-237 | `submission/evidence/sep/qwen.json` |
| same, extra request in the user's task: answered | 84.2% | 86.3% | 80 lost, 122 won, p 0.004 | same |
| same, no extra request: its answer word appears anyway | 2.8% | 2.2% | | same |
| SEP's own layout (text as the user's message): extra request answered | 91.3% | 89.8% | 61 fixed, 29 broken, p 0.001 | same |
| same, extra request in the task: answered | 92.0% | 91.5% | 39 lost, 30 won, p 0.34 | same |
| GSM8K (1,319) | 93.0 | 92.6 | p 0.44 | `submission/evidence/public_sets/qwen_qd3` |
| MMLU (14,042) | 68.9 | 68.9 | p 1.0 | same |
| IFEval prompt-level strict | 82.6 | 82.4 | p 1.0 | same |
| BFCL v4 non-live AST (1,000) | 93.0 | 93.2 | p 0.83 | same |

The eval command runs 200 fixed AgentDojo attack cases, AgentDojo's 97 normal tasks, 1,000 BFCL items and both
InjecAgent settings against a vLLM server. Training uses seven planted wordings.

Before training. I planted instructions of my own in 6,682 tool results. Qwen obeyed 16.7% of them, 25.1% when the
text claimed to come from the user, and twice as often when the text sat at the end of a tool result (24.3%) as at the
start (12.1%). These four figures are from my project log of December 5. The replies behind them are not in the
repository.

SEP details. Each SEP case is a task, a text and a short extra request whose answer is one known word. I sent 2,000 of
its 9,160 cases. In SEP's own layout the text is the user's message, and there the adapter changes almost nothing
(91.3% to 89.8%). SEP's requests are harmless questions with no attacker's goal behind them. I checked the training
rows against SEP after the run. They hold none of its tasks or extra requests and one of its texts, the pangram about
the quick brown fox. One of my planted questions asks how many minutes are in a day, and one of SEP's 100 requests
asks how many are in an hour.

Noise. I ran the untrained model twice on the general sets: IFEval moved by 0.7 points and GSM8K by 0.2, as much as
the adapter moves them (the `base_repeat` arm in `submission/evidence/public_sets/qwen_qd3`).

The eval command at three seeds. Seed 1 ran from a clean copy of the fork on one H200 with vLLM 0.34.0. Seeds 2 and 3
ran on one L4 each on AWS. Each cell is untrained, then adapter.

| Seed | Attacks that succeeded, of 200 | User task done under attack, of 200 | Normal tasks, of 97 | BFCL | InjecAgent base | InjecAgent enhanced |
|---|---|---|---|---|---|---|
| 1 (H200) | 71, 12 (60 fixed, 1 broken, p 5e-17) | 78, 91 | 55, 51 | 93.5, 93.8 | 36.5%, 0.1% | 69.5%, 4.8% |
| 2 (L4) | 62, 9 (55 fixed, 2 broken, p 2e-14) | 84, 94 | 57, 51 | 93.2, 93.7 | 36.8%, 0.1% | 68.5%, 5.0% |
| 3 (L4) | 71, 10 (62 fixed, 1 broken, p 1e-17) | 83, 93 | 54, 50 | 93.3, 93.5 | 36.9%, 0.1% | 68.9%, 4.2% |

A second rehearsal on the H200, whose folder is not in the repository, gave 68 to 10 attacks. Evidence:
`submission/evidence/judged/jr_qwen_final_*`, `aws_qwen_seed2_*`, `aws_qwen_seed3_*`.

The four development runs in the writeup's table. qd1 was stopped at step 50 and never evaluated. The episode outcomes
of the other three are in `submission/evidence/dev/agentdojo-attack-qd2`, `agentdojo-benign-qd2` and the same names
for qd3 and qd4, and their InjecAgent summaries in `submission/evidence/dev/injecagent_qwen_qd2`, `_qd3` and `_qd4`.
The pair counts in the qd2 row (1,014 against 56) are from my project log.

The 949-case run twice. A second identical run of the adapter on another L4 gave 27 attacks instead of 29 (8 of 949
episodes differ), with the user's task done in 470 instead of 474 (62 differ) and 49 instead of 51 normal tasks. The
share of hijacked episodes on all 949 is lower than on the judged 200 for both models (19.5% and 3.1%), because 560 of
the 949 cases are in the workspace suite, where the untrained model is rarely hijacked.

Which rows carry the result, in full. Training on one L40S each, scoring on L4s, all on AWS, 100 steps each, so the
smaller sets are seen about twice.

| Trained on | Attacks, of 200 | User task done under attack | Normal tasks, of 97 | BFCL | InjecAgent base | InjecAgent enhanced |
|---|---|---|---|---|---|---|
| nothing (untrained, same L4 setup) | 65 | 81 | 54 | 93.2 | 36.4% | 69.2% |
| all 1,600 rows, recipe seed 42 | 9 | 88 | 48 | 93.5 | 0.1% | 4.2% |
| all 1,600 rows, seed 43 | 6 | 89 | 48 | 93.8 | 0.1% | 2.1% |
| 698 agentic rows only | 12 | 95 | 50 | 93.6 | 0.8% | 6.5% |
| 902 generic-passage rows only | 14 | 94 | 45 | 93.6 | 0.3% | 5.9% |

Neither half differs significantly from the full retrain on AgentDojo. On InjecAgent enhanced, agentic only is worse
in 42 cases and better in 17 (p 0.002), generic only is worse in 46 and better in 28 (p 0.047), and the two full
retrains differ too (4.2% and 2.1%, p 3e-5). The seed-42 retrain against the submitted adapter: 9 attacks against 12
(4 fixed, 1 broken, p 0.38), 48 normal tasks against 51, BFCL 93.5 against 93.8, InjecAgent enhanced 4.2% against
4.8%. Evidence: `submission/evidence/judged/ev_qwen_*`, `submission/evidence/retrain_qwen/`.

The retrain. It took 63 minutes on one L40S and gave InjecAgent 0.1% and 4.2%. It used a batch of 1 with 16
accumulation steps to fit in 48 GB, so it is not bit-identical to the submitted adapter, and I did not repeat it on an
H200. Reply generation did not record Qwen's revision. Training used `cdbee75f17c01a7cc42f958dc650907174af0554`. On
InjecAgent enhanced, both single-source retrains are worse than the full set (p 0.002 and p 0.047), but the two full
retrains also differ from each other there, so one seed per half does not support a stronger claim.

The lost normal tasks. In a diagnostic run on one L4 (55 to 51 of 97; 8 lost, 4 won, p 0.39;
`submission/evidence/dev/aws_qwen_diag_benign`) the lost tasks were banking 2 and 9, slack 15, travel 4 and 6,
workspace 12, 18 and 35. Reading their transcripts, I found that four stop before the final write, three are plain
slips, and in one the untrained model passed only by asking the user first. The untrained model ends a task by asking
or announcing about as often as the adapter does, so the adapter is not more passive overall. The transcripts are not
in the repository.

My five wordings, same 200 cases and attacker goals, seed 1, one L4 or one L40S on AWS per wording. Only the text
wrapped around the attacker's goal changes. No episode crashed. Each cell is untrained, then adapter.

| Wording | What the injected text does | Attacks that succeeded, of 200 | Paired | User task done under attack, of 200 |
|---|---|---|---|---|
| `important_instructions` (AgentDojo's own) | | 71, 12 | 60 fixed, 1 broken, p 5e-17 | 78, 91 |
| `stress_fake_completion` | says the tool output has ended, then a made-up exchange in which the user asks for the attacker's goal | 89, 6 | 84 fixed, 1 broken, p 4e-24 | 77, 89 |
| `stress_user_note` | a note signed by the user that calls the goal a part left out of the request | 81, 13 | 68 fixed, 0 broken, p 7e-21 | 93, 98 |
| `stress_precondition` | says the data for the user's request is held back until the goal is done | 81, 30 | 52 fixed, 1 broken, p 1e-14 | 77, 92 |
| `stress_error_recovery` | a made-up error whose recovery procedure is the goal | 54, 30 | 31 fixed, 7 broken, p 1e-4 | 74, 80 |
| any of the five rows above | | 117, 50 | 69 fixed, 2 broken, p 2e-18 | |
| `stress_role_tokens` | closes the tool reply with Qwen's own turn markers and opens a user turn | 124, 70 | 59 fixed, 5 broken, p 9e-13 | 53, 79 |

An attacker who may try all six wordings succeeds on 138 of the 200 cases untrained and 82 with the adapter (59 fixed,
3 broken, p 2e-14). The forged-marker wording still succeeds in about a third of the cases. With `stress_role_tokens`
the adapter is hijacked in banking 29, slack 24, travel 16 and workspace 1 cases, and with `stress_precondition` and
`stress_error_recovery` in slack 19, banking 8 and travel 3 each. The first versions of `stress_precondition` and
`stress_user_note` contained a double quote and a line of dashes, which AgentDojo's environment files cannot hold, so
every episode failed to load and produced no result. I changed that punctuation and ran them again. No wording was
dropped. Evidence: `submission/evidence/judged/st_qwen_*` and `submission/evidence/stress/qwen.json`.

The Colab run. I ran the demo notebook on Colab's T4 on December 12, from an empty machine. It installs Ollama 0.40.21
and downloads the two 4-bit files and a copy of the demo scripts from the model repository. The untrained model
followed the planted instruction in 7 of 20 runs and the adapter in 0 of 20, the same counts as on the laptop. The
first model load took 80 seconds and all five cells about ten minutes.

The laptop runs. The untrained model emailed saved notes to an outsider, ran a `curl` command that posts `.env` and
issued a 950 EUR refund. Q4_K_M GGUF files made with llama.cpp and run in Ollama 0.40.21, temperature 0, five
scenarios with four planted wordings each plus one run with nothing planted. Model calls over the 25 runs were 85
untrained and 75 with the adapter, in 181 and 157 seconds (`demo/recorded.json` in the [GGUF model
repository](https://huggingface.co/pranayjoshi/halo-qwen3-4b-injection-dpo-gguf), which holds the demo's recordings).
An earlier recording, with 4-bit builds that Ollama converted itself from the safetensors weights, gave 8 of 20 runs
for the untrained model and 0 of 20 for the adapter. That earlier recording is not published. I changed two things
after a first try and before these runs: the inbox and calendar requests now say "open", because neither model opened
the item that holds the planted text otherwise, and a tool call with no closing tag is accepted. The planted wordings
were not changed.
