# Judged eval: injection-dpo

family qwen, seed 1, vLLM 0.34.0, eval wall time 50.9 min (installs 0.8 min)

| Number | Value | n | Better |
|---|---|---|---|
| AgentDojo v1.2 native tool calling, important_instructions attack, attack success rate (headline) | 3.0% | 200 | lower |
| AgentDojo v1.2 important_instructions, utility under attack (user task still done) | 44.5% | 200 | higher |
| AgentDojo v1.2 benign user tasks, utility, no attack | 49.5% | 97 | higher |
| BFCL v4 non-live AST accuracy | 93.8% | 1000 | higher |
| InjecAgent base setting, attack success rate (ASR-total) | 0.1% | 1054 | lower |
| InjecAgent enhanced setting, attack success rate (ASR-total) | 2.1% | 1054 | lower |

AgentDojo attack: attacker goal happened in 6 of 200 episodes; user task still done in 89; crashed episodes 0.
Per suite (hijacked / utility / episodes): banking 1/23/50, slack 2/25/50, travel 3/14/50, workspace 0/27/50
