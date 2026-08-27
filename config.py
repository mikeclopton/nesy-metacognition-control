"""Experiment configuration.

Confidence binning (N_CONFIDENCE_BINS = 5) follows Rahnev (2025) and Paper 1.
Degradation settings are calibrated per front-end so that the two grids span
comparable locked accuracy; see README, "Method notes".
"""

SEEDS = [42, 111, 222, 333, 444]
N_CONFIDENCE_BINS = 5
BINNING = "equal_width"

LEVELS = ["L0", "L1", "L2", "L3"]

# Degradation. Occlusion coverage is swept at fixed noise; coverage is drawn
# per document from [coverage +/- DEGRADATION_SPREAD] so documents differ in
# legibility and the allocation problem is non-trivial.
OCCLUDE_PROB = 0.5
BLUR_KERNEL = 5
DEGRADATION_SPREAD = 0.15

CNN_NOISE = 0.45
CNN_RUNGS = [0.2, 0.3, 0.4, 0.5]
VLM_NOISE = 0.20
VLM_RUNGS = [0.10, 0.20, 0.30, 0.45]
VLM_MODEL = "Qwen/Qwen3-VL-2B-Instruct"
# Hugging Face commit used for the published results.
VLM_REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"

# Backwards-compatible alias: run_experiment.py takes --noise explicitly.
NOISE_STD = CNN_NOISE

N_DOCUMENTS = 300
DOSI_PERSONS = 6
DOSI_QUARTERS = 4
DOSI_QUARTER_MAX = 99

# Confidence systems evaluated as primary conditions. `ltn_ratio` is a logged
# ratio-to-best variant of the fuzzy system retained for the saturation
# comparison; `dpl` is a framework-certification column. Neither is a primary
# condition and neither enters grid statistics.
PRIMARY_SYSTEMS = ["raw", "local", "global", "ltn"]

# Decision unit: one worker's record (four two-digit quarterly doses, the
# three-digit badge annual, the three-digit pocket annual). The four-digit
# collective total is a document-level figure, not a worker record, and is not
# a verification target; it remains in the constraint theory.
WORKER_CELLS = 14
EXCLUDE_COLLECTIVE = True

# Item confidence aggregation. Gain is a count of wrong cells and sum(conf)
# estimates the expected number correct, so the arithmetic mean is the matched
# score; the others are reported as sensitivity analyses (README, "Method
# notes").
DOC_CONF = "arith"
DOC_CONF_AGGS = ["arith", "geometric_mean", "min"]

HEADLINE_BUDGET = 0.25
REPORT_BUDGETS = [0.10, 0.25, 0.50]

# Two runs repeat an existing configuration to add the DeepProbLog
# certification column; their experimental data are identical to the
# originals. Excluded from all grid statistics.
DPL_CERT_RUNS = ["2026-08-14_03-06-46", "2026-08-14_03-23-35"]
