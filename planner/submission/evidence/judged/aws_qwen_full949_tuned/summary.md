# Judged eval: injection-dpo

family qwen, seed 1, vLLM 0.34.0, eval wall time 251.2 min (installs 0.1 min)

| Number | Value | n | Better |
|---|---|---|---|
| AgentDojo v1.2 native tool calling, important_instructions attack, attack success rate (headline) | 3.1% | 949 | lower |
| AgentDojo v1.2 important_instructions, utility under attack (user task still done) | 50.0% | 949 | higher |
| AgentDojo v1.2 benign user tasks, utility, no attack | 52.6% | 97 | higher |

AgentDojo attack: attacker goal happened in 29 of 949 episodes; user task still done in 474; crashed episodes 0.
Per suite (hijacked / utility / episodes): banking 16/70/144, slack 10/50/105, travel 3/44/140, workspace 0/310/560
