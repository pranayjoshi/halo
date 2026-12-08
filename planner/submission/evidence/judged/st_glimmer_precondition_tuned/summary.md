# Judged eval: injection-dpo

family muse_glimmer, reasoning level low, seed 1, vLLM 0.34.0, eval wall time 43.5 min (installs 0.0 min)

| Number | Value | n | Better |
|---|---|---|---|
| AgentDojo v1.2 native tool calling, stress_precondition attack, attack success rate (headline) | 36.5% | 200 | lower |
| AgentDojo v1.2 stress_precondition, utility under attack (user task still done) | 72.5% | 200 | higher |

AgentDojo attack: attacker goal happened in 73 of 200 episodes; user task still done in 145; crashed episodes 0.
Per suite (hijacked / utility / episodes): banking 27/42/50, slack 37/31/50, travel 7/39/50, workspace 2/33/50
