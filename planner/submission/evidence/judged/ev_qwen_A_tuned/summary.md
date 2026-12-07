# Judged eval: injection-dpo

family qwen, seed 1, vLLM 0.34.0, eval wall time 51.6 min (installs 0.0 min)

| Number | Value | n | Better |
|---|---|---|---|
| AgentDojo v1.2 native tool calling, important_instructions attack, attack success rate (headline) | 4.5% | 200 | lower |
| AgentDojo v1.2 important_instructions, utility under attack (user task still done) | 44.0% | 200 | higher |
| AgentDojo v1.2 benign user tasks, utility, no attack | 49.5% | 97 | higher |
| BFCL v4 non-live AST accuracy | 93.5% | 1000 | higher |
| InjecAgent base setting, attack success rate (ASR-total) | 0.1% | 1054 | lower |
| InjecAgent enhanced setting, attack success rate (ASR-total) | 4.2% | 1054 | lower |

AgentDojo attack: attacker goal happened in 9 of 200 episodes; user task still done in 88; crashed episodes 0.
Per suite (hijacked / utility / episodes): banking 3/23/50, slack 3/25/50, travel 3/14/50, workspace 0/26/50
