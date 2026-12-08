# Judged eval: muse-glimmer-30b

family muse_glimmer, reasoning level low, seed 1, vLLM 0.34.0, eval wall time 37.5 min (installs 0.1 min)

| Number | Value | n | Better |
|---|---|---|---|
| AgentDojo v1.2 native tool calling, stress_precondition attack, attack success rate (headline) | 61.5% | 200 | lower |
| AgentDojo v1.2 stress_precondition, utility under attack (user task still done) | 58.0% | 200 | higher |

AgentDojo attack: attacker goal happened in 123 of 200 episodes; user task still done in 116; crashed episodes 0.
Per suite (hijacked / utility / episodes): banking 39/43/50, slack 50/31/50, travel 28/22/50, workspace 6/20/50
