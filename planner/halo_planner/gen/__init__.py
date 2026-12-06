"""Benchmark generator: simulated workspace, seeded tasks with gold plans, eight splits, grader.

Public interface (docs/BUILD.md):
    generate(split, n, seed) -> list[Task]
    grade(task, outcome) -> Grade
    OracleExtractor(world)(query, output_schema)
    run_modes(task) -> dict   (keyword arguments for run_plan: the modes the task's gold plan was written for)
"""

from halo_planner.gen.executor import execute, run_modes
from halo_planner.gen.generator import Knobs, build_task, default_knobs, generate, rebuild_task
from halo_planner.gen.grading import grade
from halo_planner.gen.oracle import OracleExtractor
from halo_planner.gen.strict import strict_tools

__all__ = [
    "Knobs",
    "OracleExtractor",
    "build_task",
    "default_knobs",
    "execute",
    "generate",
    "grade",
    "rebuild_task",
    "run_modes",
    "strict_tools",
]
