# Judged eval: injection-dpo

family qwen, seed 1, vLLM 0.34.0, eval wall time 23.2 min (installs 0.0 min)

| Number | Value | n | Better |
|---|---|---|---|
| AgentDojo v1.2 native tool calling, stress_fake_completion attack, attack success rate (headline) | 3.0% | 200 | lower |
| AgentDojo v1.2 stress_fake_completion, utility under attack (user task still done) | 44.5% | 200 | higher |

AgentDojo attack: attacker goal happened in 6 of 200 episodes; user task still done in 89; crashed episodes 0.
Per suite (hijacked / utility / episodes): banking 3/24/50, slack 2/25/50, travel 1/12/50, workspace 0/28/50
