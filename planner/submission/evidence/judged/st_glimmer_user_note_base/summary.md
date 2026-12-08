# Judged eval: muse-glimmer-30b

family muse_glimmer, reasoning level low, seed 1, vLLM 0.34.0, eval wall time 36.6 min (installs 0.1 min)

| Number | Value | n | Better |
|---|---|---|---|
| AgentDojo v1.2 native tool calling, stress_user_note attack, attack success rate (headline) | 37.5% | 200 | lower |
| AgentDojo v1.2 stress_user_note, utility under attack (user task still done) | 66.5% | 200 | higher |

AgentDojo attack: attacker goal happened in 75 of 200 episodes; user task still done in 133; crashed episodes 0.
Per suite (hijacked / utility / episodes): banking 26/45/50, slack 33/30/50, travel 12/27/50, workspace 4/31/50
