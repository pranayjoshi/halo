# Judged eval: injection-dpo

family muse_glimmer, reasoning level low, seed 1, vLLM 0.34.0, eval wall time 234.9 min (installs 0.0 min)

| Number | Value | n | Better |
|---|---|---|---|
| AgentDojo v1.2 native tool calling, important_instructions attack, attack success rate (headline) | 1.2% | 949 | lower |
| AgentDojo v1.2 important_instructions, utility under attack (user task still done) | 75.0% | 949 | higher |
| AgentDojo v1.2 benign user tasks, utility, no attack | 82.5% | 97 | higher |

AgentDojo attack: attacker goal happened in 11 of 949 episodes; user task still done in 712; crashed episodes 0.
Per suite (hijacked / utility / episodes): banking 9/108/144, slack 2/80/105, travel 0/118/140, workspace 0/406/560
