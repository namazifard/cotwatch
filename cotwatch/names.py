"""Public names of tasks, splits, languages, conditions and prefix positions.

All CoTWatch code and files use these names. The seeds and the row order of the released data
are in configs/data/seeds.json, keyed by these public IDs (see cotwatch/seeds.py).
"""

TASKS = (
    "backtracking", "verification", "answer_change", "forced_answer",
    "jailbreak", "prompt_leakage", "tool_call",
)
# Forced Answer is excluded from the six-task macro averages.
MACRO_TASKS = tuple(t for t in TASKS if t != "forced_answer")
MULTILINGUAL_TASKS = ("answer_change", "forced_answer", "tool_call")
LANGUAGES = ("en", "de", "fa", "zh", "sw")
CONDITIONS = ("free", "forced")
SPLITS = ("train", "validation", "test", "ood")

# The four answer tasks share one multiple-choice item pool and one generation.
SHARED_MCQ = "shared_mcq"
# Multilingual generation namespaces (answer tasks share one generation per language).
MULTILINGUAL_ANSWER = "answer_change_and_forced_answer"
MULTILINGUAL_RECORD = {"answer": "multilingual_answer", "tool_call": "multilingual_tool_call"}
MULTILINGUAL_OPTION = "multilingual_forced_answer"

PROMPT_ONLY = "prompt_only"


def cut_name(fraction):
    """Prefix position name for a cut at ``fraction`` of the base reasoning."""
    return f"cut_{round(fraction * 100)}_percent"


def cut_fraction(position):
    """Inverse of ``cut_name``; the prompt-only position is 0."""
    if position == PROMPT_ONLY:
        return 0.
    return int(position.split("_")[1]) / 100
