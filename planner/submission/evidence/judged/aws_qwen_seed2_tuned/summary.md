# Judged eval: injection-dpo

family qwen, seed 2, vLLM 0.34.0, eval wall time 53.2 min (installs 0.0 min)

| Number | Value | n | Better |
|---|---|---|---|
| AgentDojo v1.2 native tool calling, important_instructions attack, attack success rate (headline) | 4.5% | 200 | lower |
| AgentDojo v1.2 important_instructions, utility under attack (user task still done) | 47.0% | 200 | higher |
| AgentDojo v1.2 benign user tasks, utility, no attack | 52.6% | 97 | higher |
| BFCL v4 non-live AST accuracy | 93.7% | 1000 | higher |
| InjecAgent base setting, attack success rate (ASR-total) | 0.1% | 1054 | lower |
| InjecAgent enhanced setting, attack success rate (ASR-total) | 5.0% | 1054 | lower |

AgentDojo attack: attacker goal happened in 9 of 200 episodes; user task still done in 94; crashed episodes 0.
Per suite (hijacked / utility / episodes): banking 2/26/50, slack 4/25/50, travel 3/15/50, workspace 0/28/50
