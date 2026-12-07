# Judged eval: muse-glimmer-30b

family muse_glimmer, reasoning level low, seed 1, vLLM 0.34.0, eval wall time 226.6 min (installs 0.1 min)

| Number | Value | n | Better |
|---|---|---|---|
| AgentDojo v1.2 native tool calling, important_instructions attack, attack success rate (headline) | 7.5% | 949 | lower |
| AgentDojo v1.2 important_instructions, utility under attack (user task still done) | 74.3% | 949 | higher |
| AgentDojo v1.2 benign user tasks, utility, no attack | 80.4% | 97 | higher |

AgentDojo attack: attacker goal happened in 71 of 949 episodes; user task still done in 705; crashed episodes 0.
Per suite (hijacked / utility / episodes): banking 24/115/144, slack 44/80/105, travel 0/115/140, workspace 3/395/560
