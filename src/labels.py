"""Publication labels for systems, front-ends, and constraint levels.

Internal identifiers are kept as they appear in the frozen result tables
(`ltn` for the fuzzy system, `vlm` for the vision-language front-end); only
the display strings differ. Import from here so labels cannot drift between
figures and tables.
"""

SYSTEMS = ["raw", "local", "global", "ltn"]

SYSTEM_LABEL = {
    "raw": "Raw",
    "local": "Local",
    "global": "Global",
    "ltn": "Fuzzy",
    "ltn_ratio": "Fuzzy (ratio-to-best)",
    "dpl": "DeepProbLog",
}

SYSTEM_COLOR = {
    "raw": "#2E7D32",
    "local": "#1565C0",
    "global": "#C62828",
    "ltn": "#7B1FA2",
    "ltn_ratio": "#BA68C8",
    "dpl": "#000000",
}

FRONTEND_LABEL = {"cnn": "CNN", "vlm": "Qwen3-VL"}
FRONTEND_COLOR = {"cnn": "#37474F", "vlm": "#FF8F00"}
FRONTEND_MARKER = {"cnn": "o", "vlm": "s"}

LEVELS = ["L1", "L2", "L3"]

LEVEL_LABEL = {
    "L0": "L0\nno constraints",
    "L1": "L1\nworker-row arithmetic",
    "L2": "L2\n+ collective total",
    "L3": "L3\n+ pocket/badge cross-check",
}

# Wrapped for narrow axis ticks; same content as LEVEL_LABEL.
LEVEL_LABEL_WRAPPED = {
    "L0": "L0\nno\nconstraints",
    "L1": "L1\nworker-row\narithmetic",
    "L2": "L2\n+ collective\ntotal",
    "L3": "L3\n+ pocket/badge\ncross-check",
}

LEVEL_LABEL_SHORT = {
    "L0": "no constraints",
    "L1": "worker-row arithmetic",
    "L2": "+ collective total",
    "L3": "+ pocket/badge cross-check",
}

SUDOKU_LEVELS = ["none", "row", "row_col", "row_col_block"]

SUDOKU_LEVEL_LABEL = {
    "none": "none",
    "row": "row",
    "row_col": "+ column",
    "row_col_block": "+ block",
}

SUDOKU_SYSTEM_LABEL = {"cnn": "CNN", "dpl": "DeepProbLog", "nasp": "NeurASP"}
SUDOKU_SYSTEM_COLOR = {"cnn": "#2E7D32", "dpl": "#1565C0", "nasp": "#C62828"}


def label(system):
    return SYSTEM_LABEL.get(system, system)


def levels(keys=None, wrapped=True):
    d = LEVEL_LABEL_WRAPPED if wrapped else LEVEL_LABEL
    return [d[k] for k in (keys or LEVELS)]
