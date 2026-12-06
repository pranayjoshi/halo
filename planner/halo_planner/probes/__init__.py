"""General-ability regression probes: instruction following, maths, knowledge and native tool calling.

    python -m halo_planner.probes --backend transformers --model Qwen/Qwen3-4B-Instruct-2507 --seed 1 --out DIR
    python -m halo_planner.probes --backend openai --base-url http://localhost:8000/v1 --model NAME --seed 1 --out DIR
    python -m halo_planner.probes aggregate DIR
    python -m halo_planner.probes compare --base DIR_A --other DIR_B

In-process use, with a backend that is already loaded (no second model load):

    from halo_planner.probes import run_probes, write_outputs
    summary, records = run_probes(backend, seed=seed)
"""

from halo_planner.probes.runner import (  # noqa: F401
    SUITES, build_items, recompute, run_items, run_probes, summarize, write_outputs,
)
