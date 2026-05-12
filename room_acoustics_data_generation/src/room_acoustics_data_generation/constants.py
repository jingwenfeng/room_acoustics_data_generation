"""Project constants derived from the paper and prompt."""

DEFAULT_SOUND_SPEED = 340.0
DEFAULT_SAMPLE_RATE = 8000
DEFAULT_RIR_LENGTH = 4096
DEFAULT_RIR_DURATION_SECONDS = DEFAULT_RIR_LENGTH / DEFAULT_SAMPLE_RATE

PAPER_SYNTHETIC_SIZE = 400_000
PAPER_SPLIT_RATIO = {"train": 0.7, "validation": 0.2, "test": 0.1}
PAPER_ROOM_DIMENSION_RANGES = {
    "x": (6.0, 10.0),
    "y": (5.0, 8.0),
    "z": (4.0, 6.0),
}
PAPER_REFLECTION_COEFFICIENT_RANGE = (0.0, 1.0)

DATASET_NAMES = [
    "synthetic_clean",
    "synthetic_semiblind",
    "synthetic_reflection",
    "synthetic_frequency_dependent",
    "synthetic_averaging",
    "synthetic_augmented_transfer",
    "synthetic_linking",
    "real_but_reverbdb",
]

GENERATED_DATASET_NAMES = [name for name in DATASET_NAMES if name.startswith("synthetic_")]

OUTPUT_DIR_NAMES = {
    "manifests": "outputs/dataset_manifests",
    "reports": "outputs/dataset_reports",
    "figures": "outputs/figures",
    "logs": "outputs/logs",
}

WALL_COEFFICIENT_ORDER = ["x_min", "x_max", "y_min", "y_max", "z_min", "z_max"]
