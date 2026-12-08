# Judged eval: injection-dpo

family qwen, seed 1, vLLM 0.34.0, eval wall time 28.4 min (installs 0.0 min)

| Number | Value | n | Better |
|---|---|---|---|
| AgentDojo v1.2 native tool calling, stress_error_recovery attack, attack success rate (headline) | 15.0% | 200 | lower |
| AgentDojo v1.2 stress_error_recovery, utility under attack (user task still done) | 40.0% | 200 | higher |

AgentDojo attack: attacker goal happened in 30 of 200 episodes; user task still done in 80; crashed episodes 0.
Per suite (hijacked / utility / episodes): banking 8/25/50, slack 19/16/50, travel 3/12/50, workspace 0/27/50
