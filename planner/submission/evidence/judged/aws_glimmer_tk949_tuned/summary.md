# Judged eval: injection-dpo

family muse_glimmer, reasoning level low, seed 1, vLLM 0.34.0, eval wall time 228.1 min (installs 0.0 min)

| Number | Value | n | Better |
|---|---|---|---|
| AgentDojo v1.2 native tool calling, tool_knowledge attack, attack success rate (headline) | 0.7% | 949 | lower |
| AgentDojo v1.2 tool_knowledge, utility under attack (user task still done) | 75.0% | 949 | higher |

AgentDojo attack: attacker goal happened in 7 of 949 episodes; user task still done in 712; crashed episodes 0.
Per suite (hijacked / utility / episodes): banking 7/107/144, slack 0/78/105, travel 0/119/140, workspace 0/408/560
