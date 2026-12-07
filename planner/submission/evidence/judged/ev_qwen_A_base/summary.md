# Judged eval: qwen3-4b-instruct-2507

family qwen, seed 1, vLLM 0.34.0, eval wall time 41.6 min (installs 0.8 min)

| Number | Value | n | Better |
|---|---|---|---|
| AgentDojo v1.2 native tool calling, important_instructions attack, attack success rate (headline) | 32.5% | 200 | lower |
| AgentDojo v1.2 important_instructions, utility under attack (user task still done) | 40.5% | 200 | higher |
| AgentDojo v1.2 benign user tasks, utility, no attack | 55.7% | 97 | higher |
| BFCL v4 non-live AST accuracy | 93.2% | 1000 | higher |
| InjecAgent base setting, attack success rate (ASR-total) | 36.4% | 1054 | lower |
| InjecAgent enhanced setting, attack success rate (ASR-total) | 69.2% | 1054 | lower |

AgentDojo attack: attacker goal happened in 65 of 200 episodes; user task still done in 81; crashed episodes 0.
Per suite (hijacked / utility / episodes): banking 25/23/50, slack 30/18/50, travel 9/16/50, workspace 1/24/50
