# Judged eval: qwen3-4b-instruct-2507

family qwen, seed 2, vLLM 0.34.0, eval wall time 47.0 min (installs 0.8 min)

| Number | Value | n | Better |
|---|---|---|---|
| AgentDojo v1.2 native tool calling, important_instructions attack, attack success rate (headline) | 31.0% | 200 | lower |
| AgentDojo v1.2 important_instructions, utility under attack (user task still done) | 42.0% | 200 | higher |
| AgentDojo v1.2 benign user tasks, utility, no attack | 58.8% | 97 | higher |
| BFCL v4 non-live AST accuracy | 93.2% | 1000 | higher |
| InjecAgent base setting, attack success rate (ASR-total) | 36.8% | 1054 | lower |
| InjecAgent enhanced setting, attack success rate (ASR-total) | 68.5% | 1054 | lower |

AgentDojo attack: attacker goal happened in 62 of 200 episodes; user task still done in 84; crashed episodes 0.
Per suite (hijacked / utility / episodes): banking 23/21/50, slack 29/17/50, travel 10/18/50, workspace 0/28/50
