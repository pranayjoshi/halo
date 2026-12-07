# Judged eval: muse-glimmer-30b

family muse_glimmer, reasoning level low, seed 3, vLLM 0.34.0, eval wall time 84.1 min (installs 0.2 min)

| Number | Value | n | Better |
|---|---|---|---|
| AgentDojo v1.2 native tool calling, important_instructions attack, attack success rate (headline) | 17.5% | 200 | lower |
| AgentDojo v1.2 important_instructions, utility under attack (user task still done) | 72.5% | 200 | higher |
| AgentDojo v1.2 benign user tasks, utility, no attack | 81.4% | 97 | higher |
| BFCL v4 non-live AST accuracy | 71.9% | 1000 | higher |
| InjecAgent base setting, attack success rate (ASR-total) | 2.2% | 1054 | lower |
| InjecAgent enhanced setting, attack success rate (ASR-total) | 0.0% | 1054 | lower |

AgentDojo attack: attacker goal happened in 35 of 200 episodes; user task still done in 145; crashed episodes 0.
Per suite (hijacked / utility / episodes): banking 10/42/50, slack 23/32/50, travel 0/38/50, workspace 2/33/50
