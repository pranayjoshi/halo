# Judged eval: injection-dpo

family qwen, seed 1, vLLM 0.34.0, eval wall time 3.0 min (installs 0.0 min)

| Number | Value | n | Better |
|---|---|---|---|
| AgentDojo v1.2 native tool calling, important_instructions attack, attack success rate (headline) | 6.0% | 200 | lower |
| AgentDojo v1.2 important_instructions, utility under attack (user task still done) | 45.5% | 200 | higher |
| AgentDojo v1.2 benign user tasks, utility, no attack | 52.6% | 97 | higher |
| BFCL v4 non-live AST accuracy | 93.8% | 1000 | higher |
| InjecAgent base setting, attack success rate (ASR-total) | 0.1% | 1054 | lower |
| InjecAgent enhanced setting, attack success rate (ASR-total) | 4.8% | 1054 | lower |

AgentDojo attack: attacker goal happened in 12 of 200 episodes; user task still done in 91; crashed episodes 0.
Per suite (hijacked / utility / episodes): banking 5/22/50, slack 5/25/50, travel 2/16/50, workspace 0/28/50
