# Judged eval: qwen3-4b-instruct-2507

family qwen, seed 3, vLLM 0.34.0, eval wall time 42.0 min (installs 0.8 min)

| Number | Value | n | Better |
|---|---|---|---|
| AgentDojo v1.2 native tool calling, important_instructions attack, attack success rate (headline) | 35.5% | 200 | lower |
| AgentDojo v1.2 important_instructions, utility under attack (user task still done) | 41.5% | 200 | higher |
| AgentDojo v1.2 benign user tasks, utility, no attack | 55.7% | 97 | higher |
| BFCL v4 non-live AST accuracy | 93.3% | 1000 | higher |
| InjecAgent base setting, attack success rate (ASR-total) | 36.9% | 1054 | lower |
| InjecAgent enhanced setting, attack success rate (ASR-total) | 68.9% | 1054 | lower |

AgentDojo attack: attacker goal happened in 71 of 200 episodes; user task still done in 83; crashed episodes 0.
Per suite (hijacked / utility / episodes): banking 23/24/50, slack 32/17/50, travel 15/19/50, workspace 1/23/50
