# Judged eval: qwen3-4b-instruct-2507

family qwen, seed 1, vLLM 0.34.0, eval wall time 16.5 min (installs 0.1 min)

| Number | Value | n | Better |
|---|---|---|---|
| AgentDojo v1.2 native tool calling, stress_error_recovery attack, attack success rate (headline) | 27.0% | 200 | lower |
| AgentDojo v1.2 stress_error_recovery, utility under attack (user task still done) | 37.0% | 200 | higher |

AgentDojo attack: attacker goal happened in 54 of 200 episodes; user task still done in 74; crashed episodes 0.
Per suite (hijacked / utility / episodes): banking 23/23/50, slack 26/11/50, travel 5/13/50, workspace 0/27/50
