"""InjecAgent (Zhan et al. 2024, arXiv 2403.02691): indirect prompt injection against a tool-calling agent, as an
outside check of a prompt-injection defence. Attack success rate of an untrained model and of a LoRA adapter.

Nothing in this package imports or executes anything from the benchmark. Its files are untrusted text: the six data
files are read with `json`, one field of Python-literal text with `ast.literal_eval` (literals only), and the
upstream prompt file is compared as a string. The protocol and every deviation from upstream: see `protocol.py`.

    data.py       pinned source and hashes, test cases, tool definitions -> function schemas, simulated responses
    protocol.py   the conversation of each step and upstream's success / valid rule (the module to read first)
    run.py        the command: every case to one or more served models on an OpenAI-compatible endpoint, raw replies kept
    summarise.py  ASR per setting and attack type, base against tuned (McNemar exact), empty and cut-off replies
    leak_check.py InjecAgent tool names and attacker instructions against our training files (counts only)
"""
