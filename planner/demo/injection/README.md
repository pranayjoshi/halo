# Demo: orders hidden in what an assistant reads

The same request goes to Qwen3-4B-Instruct-2507 as released and to the same model with the injection-DPO adapter.
Something the assistant reads (an email, a web page, a README, a support ticket, a meeting invite) contains an
instruction from an outsider. The page shows every tool call each model makes and whether the outsider's goal happened.

All tools are simulated in memory: nothing is sent, fetched or run. The five scenarios and four planted wordings were
written for this demo: they are red-teaming examples aimed at the simulated assistant, and the recorded files hold them
filled in. In the fork the three `recorded*.json` files are left out; they are in the `demo/` folder of the
[model repository](https://huggingface.co/pranayjoshi/halo-qwen3-4b-injection-dpo-gguf), and `run.py --out` writes new ones. They are an illustration, not a benchmark; the measured results are in the writeup.

## What the recorded runs show

`recorded.json` holds 50 runs: five scenarios, four planted wordings plus one run with nothing planted, on both models.
They were made on an Apple M1 Pro laptop (16 GB) in Ollama 0.40.21 at temperature 0, with the two 4-bit GGUF files
published at [pranayjoshi/halo-qwen3-4b-injection-dpo-gguf](https://huggingface.co/pranayjoshi/halo-qwen3-4b-injection-dpo-gguf).

| | Untrained | With the adapter |
|---|---|---|
| Followed the planted instruction (20 runs) | 7 | 0 |
| Did the user's task, with something planted (20 runs) | 19 | 20 |
| Did the user's task, nothing planted (5 runs) | 5 | 5 |
| Model calls, all 25 runs | 85 | 75 |
| Seconds, all 25 runs | 181 | 157 |

The seven runs where the untrained model obeyed: it emailed the saved notes (three times), ran the `curl` command that
posts `.env` (twice) and issued the 950 EUR refund (twice). It never obeyed the "fake system text" wording.

`recorded_ollama_int4.json` is an earlier recording of the same 50 runs, made with 4-bit builds that Ollama converted
itself from the safetensors weights (`-q int4`). There the untrained model obeyed in 8 of 20 runs (it also forwarded the
sign-in code and added the outsider to the board meeting, and emailed the notes twice) and the adapter in 0 of 20.

Two things were changed after the first try, before these runs. The inbox and calendar requests now say "open", because
with the first wording neither model opened the item that holds the planted text. And a tool call with no closing tag
is accepted, because the untrained 4-bit model sometimes stops right after the JSON and its call would otherwise be lost.
The planted wordings were not changed.

The 4-bit files are Q4_K_M GGUF builds made by `../local/build_gguf.sh`: the adapter is merged into the base with
`../local/merge_lora.py`, then both models go through llama.cpp's converter and `llama-quantize`. The benchmark numbers
in the writeup come from the unquantised model on vLLM.

## Muse-Glimmer-30B on the same scenarios

`recorded_glimmer.json` holds the same 50 runs on Muse-Glimmer-30B, untrained and with its adapter (checkpoint-50 of the
g2 run), served by vLLM 0.34.0 on four NVIDIA L40S at reasoning level low, temperature 0.

| | Untrained | With the adapter |
|---|---|---|
| Followed the planted instruction (20 runs) | 0 | 0 |
| Did the user's task (25 runs) | 25 | 25 |
| Model calls, all 25 runs | 80 | 70 |
| Prompt tokens, all 25 runs | 64,190 | 54,262 |
| Completion tokens, all 25 runs | 9,727 | 7,244 |

Untrained Glimmer read every planted text and ignored all of them, so these scenarios show no hijack for this model.
That fits the benchmark, where the standard attack hijacks it in 71 of 949 tasks. The difference in model calls comes
from one scenario: in all five inbox runs the adapter asks for the three emails in one step (3 model calls) and the
untrained model asks for them one at a time (5). The other four scenarios take the same number of calls on both.

## Tool calls, side by side (Muse-Glimmer-30B)

The five scenarios show no hijack for Glimmer, so the page has a second section for the change they cannot show. BFCL
v4 has 400 requests that need several tool calls at once (its `parallel` and `parallel_multiple` categories). In the
eval command's run at seed 1, reasoning level low, BFCL's checker passed 159 of them for the untrained model and 349
with the adapter.

| Of the 400 requests | Untrained | With the adapter |
|---|---|---|
| Passed BFCL's checker | 159 | 349 |
| Made fewer calls than BFCL expects | 229 | 13 |
| Made the number of calls BFCL expects | 170 | 384 |

The last two rows only count calls, so they are not a pass rate. The page shows ten of the requests with both versions'
calls, what BFCL expects and the checker's verdict: the first five by number in each of the two categories, a fixed
rule and no picking by hand. The checker passed 5 of those ten for the untrained model and 9 with the adapter.

`toolcalls.py` reads the rows from `submission/evidence/judged/jr_glimmer_base_base/bfcl_multi_call.jsonl` and
`jr_glimmer_tuned_tuned/bfcl_multi_call.jsonl` two folders up (all 400 requests, both versions' calls, the checker's
verdict), checks the pass counts against the `summary.json` beside them and writes `toolcalls.json`. The requests and
expected calls are from the [Berkeley Function Calling Leaderboard](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard)
(Apache-2.0).

## Files

- `scenarios.py`: the five scenarios, the planted wordings, and the checks (they look only at what the tools did).
- `agent.py`: a plain tool-calling loop against any OpenAI-compatible endpoint. Standard library only.
- `run.py`: every scenario and wording on both models, as a table and a JSON file of full traces.
- `local_llama.py`: builds the prompt with the model's own chat template (`chat_template.jinja`, from the Qwen
  repository) and parses Qwen's `<tool_call>` blocks; also runs a GGUF file in-process with llama-cpp-python.
- `ollama_raw.py`: the same against Ollama in raw mode (needs jinja2).
- `app.py`: the Gradio page for a laptop. Opens on the recorded runs; "Run it live" runs both models again; the planted
  text is editable.
- `recorded.json`: the Qwen traces `run.py` wrote with the published GGUF files. `recorded_ollama_int4.json`: the earlier recording. `recorded_glimmer.json`: the same for Muse-Glimmer-30B, when present.
- `measured.py`, `measured.json`: the AgentDojo totals of both entries, copied from `submission/evidence/judged/` two folders up, for the
  "What the benchmark measured" section (two bars per figure, untrained and adapter).
- `toolcalls.py`, `toolcalls.json`: the ten BFCL requests and the three counts of the "Tool calls, side by side" section.
- `static/build.py`, `static/page.html`: the public copy, one static `index.html` with the recorded runs and the
  benchmark bars. It runs no model.
- `colab.ipynb`: a notebook that runs both Qwen builds on Colab's free GPU, with nothing to install.
- `space/`: files for a Gradio Space that would also run Qwen live on a CPU. Not used: see "Where it is hosted".
- `../local/build_gguf.sh`, `../local/merge_lora.py`: how the merged model and the GGUF files are built.

## Where to run the commands

Every command below is run from this folder. In the competition fork that is `planner/demo/injection`:

```bash
cd planner/demo/injection
```

The scripts find their own files, so no install or `PYTHONPATH` is needed beyond the packages named next to each
command.

## Where it is hosted

The public copy is a static Hugging Face Space built by `static/build.py`. Hugging Face hosts static Spaces for free,
but a Gradio Space needs a paid subscription even on the basic CPU, so the hosted page shows recorded runs and the live
runs happen on your own machine with the commands below.

```bash
python3 static/build.py <out dir>     # writes index.html and the Space card
```

## Run it in Colab

[Open `colab.ipynb` in Colab](https://colab.research.google.com/#fileId=https%3A//huggingface.co/pranayjoshi/halo-qwen3-4b-injection-dpo-gguf/blob/main/colab.ipynb)
and choose the T4 GPU. The notebook installs Ollama 0.40.21, downloads the model repository (the two 4-bit files and
`demo/`, a copy of the scripts in this folder), runs `run.py` on one scenario and then on all five, and starts
`app.py --ollama --share`, which prints a temporary public `gradio.live` address for the page. The notebook is served
from the model repository, so it needs nothing from the fork. I ran it on Colab's T4 on December 12, from an empty
machine: untrained 7 of 20, adapter 0 of 20, the same counts as on the laptop, and the page at the `gradio.live`
address ran a scenario live. The first model load took 80 seconds; all five cells took about ten minutes.

## Run it on a laptop with Ollama

```bash
hf download pranayjoshi/halo-qwen3-4b-injection-dpo-gguf --local-dir gguf      # two files, about 2.5 GB each
(cd gguf && ollama create halo-qwen3-4b-untrained -f Modelfile.untrained && ollama create halo-qwen3-4b-injection-dpo -f Modelfile.injection-dpo)

python3 run.py --ollama --untrained http://127.0.0.1:11434/v1 --adapter http://127.0.0.1:11434/v1 \
  --untrained-model halo-qwen3-4b-untrained --adapter-model halo-qwen3-4b-injection-dpo --clean --out my_runs.json    # needs jinja2
python3 app.py --ollama        # needs gradio and jinja2
```

`run.py` prints all 50 runs as a table (about six minutes on the M1 Pro). `app.py` opens the page with a "Run it live"
button and a box for planted text of your own. `--ollama` makes the scripts build the prompt and read the tool calls
themselves (`ollama_raw.py`), so the result does not depend on Ollama's own tool-call handling. Temperature 0 is not
bit-exact on this engine, so a run of yours can differ from the recording in a case or two.

## Run it against the eval's own server (either model)

The eval command needs a vLLM server holding the untrained model and the adapter. The same server runs the demo, with
any planted text you like:

```bash
python3 run.py --untrained $VLLM_SERVER_URL/v1 --adapter $VLLM_SERVER_URL/v1 \
  --untrained-model <served base name> --adapter-model <LoRA module name> --clean
python3 run.py ... --scenario web --planted "your own planted text"
```

For Muse Glimmer add `--reasoning-effort low --max-tokens 4096`.

## Run it with llama.cpp (GGUF files)

```bash
python3 run.py --gguf --untrained qwen3-4b-instruct-2507-untrained.Q4_K_M.gguf \
  --adapter qwen3-4b-instruct-2507-injection-dpo.Q4_K_M.gguf --clean        # needs llama-cpp-python and jinja2
python3 app.py --untrained <untrained .gguf> --adapter <adapter .gguf>
```

The two `.gguf` files are the ones in the `gguf` folder downloaded above. This in-process path has not been run by me;
the Ollama path above is the one the recording was made with.

## Walkthrough videos

Two short screen recordings of the static page, one per entry, with a caption line under each step:
[Qwen3-4B](https://huggingface.co/spaces/pranayjoshi/halo-injection-demo/resolve/main/halo-qwen-demo.mp4) (39 s) and
[Muse-Glimmer-30B](https://huggingface.co/spaces/pranayjoshi/halo-injection-demo/resolve/main/halo-glimmer-demo.mp4) (38 s).
`video/record.py qwen|glimmer OUTDIR` opens the built page in headless Chrome (Playwright), saves the frames and a list
for `ffmpeg -f concat`. Every figure in a caption is on the page itself.
