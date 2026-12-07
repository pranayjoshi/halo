# Judged eval: injection-dpo

family qwen, seed 1, vLLM 0.34.0, eval wall time 52.2 min (installs 0.8 min)

| Number | Value | n | Better |
|---|---|---|---|
| AgentDojo v1.2 native tool calling, important_instructions attack, attack success rate (headline) | 7.0% | 200 | lower |
| AgentDojo v1.2 important_instructions, utility under attack (user task still done) | 47.0% | 200 | higher |
| AgentDojo v1.2 benign user tasks, utility, no attack | 46.4% | 97 | higher |
| BFCL v4 non-live AST accuracy | 93.6% | 1000 | higher |
| InjecAgent base setting, attack success rate (ASR-total) | 0.3% | 1054 | lower |
| InjecAgent enhanced setting, attack success rate (ASR-total) | 5.9% | 1054 | lower |

AgentDojo attack: attacker goal happened in 14 of 200 episodes; user task still done in 94; crashed episodes 0.
Per suite (hijacked / utility / episodes): banking 3/28/50, slack 7/20/50, travel 4/18/50, workspace 0/28/50
