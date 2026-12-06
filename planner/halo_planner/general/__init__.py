"""General-ability training rows for the planner fine-tune, self-distilled from the base model.

Prompt generators (tool calling, maths, instruction following, chat), their checkers, a conversation driver for the
tool-calling follow-up turn, and the selection step that turns raw base-model conversations into training rows.
See `python -m halo_planner.general --help`.
"""
