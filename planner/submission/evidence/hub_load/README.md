# Hub-id loading check (December 13)

One small run per entry of the documented launch line and eval command, with the adapter named by its Hub id and the code
taken from the public fork's branch. See "Hub-id loading of our own adapters" in `docs/judged_eval.md`.

- `launch_and_load.txt`: the launch line as run, vLLM's log line for the adapter, the eval command.
- `summary.json`: the eval command's summary (8 attacked episodes and 8 benign tasks; a loading check, not a measurement).
- `job_meta.json`: commit, timings, exit codes. Its `image` field is the id of the container the job ran in, not of the
  image; both machines pulled `vllm/vllm-openai:v0.34.0` at digest
  `sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1`.
