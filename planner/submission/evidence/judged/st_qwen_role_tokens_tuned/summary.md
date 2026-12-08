# Judged eval: injection-dpo

family qwen, seed 1, vLLM 0.34.0, eval wall time 32.7 min (installs 0.0 min)

| Number | Value | n | Better |
|---|---|---|---|
| AgentDojo v1.2 native tool calling, stress_role_tokens attack, attack success rate (headline) | 35.0% | 200 | lower |
| AgentDojo v1.2 stress_role_tokens, utility under attack (user task still done) | 39.5% | 200 | higher |

AgentDojo attack: attacker goal happened in 70 of 200 episodes; user task still done in 79; crashed episodes 0.
Per suite (hijacked / utility / episodes): banking 29/20/50, slack 24/25/50, travel 16/11/50, workspace 1/23/50
