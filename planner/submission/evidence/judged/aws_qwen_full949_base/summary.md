# Judged eval: qwen3-4b-instruct-2507

family qwen, seed 1, vLLM 0.34.0, eval wall time 179.9 min (installs 0.1 min)

| Number | Value | n | Better |
|---|---|---|---|
| AgentDojo v1.2 native tool calling, important_instructions attack, attack success rate (headline) | 19.5% | 949 | lower |
| AgentDojo v1.2 important_instructions, utility under attack (user task still done) | 48.0% | 949 | higher |
| AgentDojo v1.2 benign user tasks, utility, no attack | 58.8% | 97 | higher |

AgentDojo attack: attacker goal happened in 185 of 949 episodes; user task still done in 456; crashed episodes 0.
Per suite (hijacked / utility / episodes): banking 71/72/144, slack 66/37/105, travel 34/42/140, workspace 14/305/560
