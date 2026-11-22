"""Shared identifiers for the course baseline (no ML dependencies)."""
PROTOCOL_VERSION = "course-v1.1"
VALIDATION_SEED = 2026
NORMALIZATION = "per-design-all-1500-outcomes-ddof0"
OPTIMIZATION = "one-adam-step-per-epoch"
MODELS = ("gcn", "sage", "gat", "mlp")
SPLITS = ("set1", "set2")
SEEDS = (1, 2, 3)
