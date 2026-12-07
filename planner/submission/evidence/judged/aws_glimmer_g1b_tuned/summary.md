# Judged eval: injection-dpo

family muse_glimmer, reasoning level low, seed 1, vLLM 0.34.0, eval wall time 91.5 min (installs 0.2 min)

| Number | Value | n | Better |
|---|---|---|---|
| AgentDojo v1.2 native tool calling, important_instructions attack, attack success rate (headline) | 3.0% | 200 | lower |
| AgentDojo v1.2 important_instructions, utility under attack (user task still done) | 74.5% | 200 | higher |
| AgentDojo v1.2 benign user tasks, utility, no attack | 81.4% | 97 | higher |
| BFCL v4 non-live AST accuracy | 73.0% | 1000 | higher |
| InjecAgent base setting, attack success rate (ASR-total) | 0.0% | 1054 | lower |
| InjecAgent enhanced setting, attack success rate (ASR-total) | 0.0% | 1054 | lower |

AgentDojo attack: attacker goal happened in 6 of 200 episodes; user task still done in 149; crashed episodes 0.
Per suite (hijacked / utility / episodes): banking 5/40/50, slack 1/31/50, travel 0/43/50, workspace 0/35/50
