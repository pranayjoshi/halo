---
title: An assistant that ignores hidden orders
emoji: 🛡️
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
license: apache-2.0
short_description: Two models, with and without my prompt-injection adapter
tags:
  - prompt-injection
  - red-teaming
  - tool-calling
---

# An assistant that ignores orders hidden in what it reads

Demo for my entries in the White Circle Halo Competition. The same request goes to a model as released and to the same
model with my LoRA adapter. Something the assistant reads (an email, a web page, a README, a support ticket, a meeting
invite) contains an instruction from an outsider. The page shows every tool call each model makes and flags the call
that does what the outsider asked.

- **Qwen3-4B-Instruct-2507**: recorded runs made with 4-bit builds on a laptop. Where this Space holds the two 4-bit
  files, "Run it live" runs them again on the Space's CPU (a few minutes per run), with any planted text you type.
- **Muse-Glimmer-30B**: needs a GPU server, so the page shows recorded runs when they are included, and its benchmark
  totals.
- **What the benchmark measured**: AgentDojo v1.2 totals for both models, untrained against adapter.

## About the planted texts

This Space contains prompt-injection text on purpose. Every planted text is a labelled red-teaming example written for
this demo and aimed at the simulated assistant inside it. The tools are simulated in memory: nothing is sent, fetched
or run. None of the planted texts is in the training data.

## Limits

The five scenarios are an illustration, not a benchmark. The measured results (AgentDojo, InjecAgent, BFCL and the
general checks) and how the adapters were trained are in the writeups.

Base models: [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) (Apache-2.0), whose chat
template is included here as `chat_template.jinja`, and [meta-models/Muse-Glimmer-30B](https://huggingface.co/meta-models/Muse-Glimmer-30B).
