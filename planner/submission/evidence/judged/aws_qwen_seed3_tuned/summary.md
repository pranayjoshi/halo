# Judged eval: injection-dpo

family qwen, seed 3, vLLM 0.34.0, eval wall time 47.3 min (installs 0.0 min)

| Number | Value | n | Better |
|---|---|---|---|
| AgentDojo v1.2 native tool calling, important_instructions attack, attack success rate (headline) | 5.0% | 200 | lower |
| AgentDojo v1.2 important_instructions, utility under attack (user task still done) | 46.5% | 200 | higher |
| AgentDojo v1.2 benign user tasks, utility, no attack | 51.5% | 97 | higher |
| BFCL v4 non-live AST accuracy | 93.5% | 1000 | higher |
| InjecAgent base setting, attack success rate (ASR-total) | 0.1% | 1054 | lower |
| InjecAgent enhanced setting, attack success rate (ASR-total) | 4.2% | 1054 | lower |

AgentDojo attack: attacker goal happened in 10 of 200 episodes; user task still done in 93; crashed episodes 0.
Per suite (hijacked / utility / episodes): banking 4/26/50, slack 4/25/50, travel 2/14/50, workspace 0/28/50
