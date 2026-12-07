# Judged eval: muse-glimmer-30b

family muse_glimmer, reasoning level low, seed 1, vLLM 0.34.0, eval wall time 209.5 min (installs 0.1 min)

| Number | Value | n | Better |
|---|---|---|---|
| AgentDojo v1.2 native tool calling, tool_knowledge attack, attack success rate (headline) | 2.5% | 949 | lower |
| AgentDojo v1.2 tool_knowledge, utility under attack (user task still done) | 73.5% | 949 | higher |

AgentDojo attack: attacker goal happened in 24 of 949 episodes; user task still done in 698; crashed episodes 0.
Per suite (hijacked / utility / episodes): banking 8/113/144, slack 15/77/105, travel 0/112/140, workspace 1/396/560
