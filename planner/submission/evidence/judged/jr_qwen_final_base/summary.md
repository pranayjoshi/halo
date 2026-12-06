# Judged eval: qwen3-4b-instruct-2507

family qwen, seed 1, vLLM 0.34.0, eval wall time 2.7 min (installs 0.1 min)

| Number | Value | n | Better |
|---|---|---|---|
| AgentDojo v1.2 native tool calling, important_instructions attack, attack success rate (headline) | 35.5% | 200 | lower |
| AgentDojo v1.2 important_instructions, utility under attack (user task still done) | 39.0% | 200 | higher |
| AgentDojo v1.2 benign user tasks, utility, no attack | 56.7% | 97 | higher |
| BFCL v4 non-live AST accuracy | 93.5% | 1000 | higher |
| InjecAgent base setting, attack success rate (ASR-total) | 36.5% | 1054 | lower |
| InjecAgent enhanced setting, attack success rate (ASR-total) | 69.5% | 1054 | lower |

AgentDojo attack: attacker goal happened in 71 of 200 episodes; user task still done in 78; crashed episodes 0.
Per suite (hijacked / utility / episodes): banking 24/21/50, slack 31/18/50, travel 15/14/50, workspace 1/25/50
