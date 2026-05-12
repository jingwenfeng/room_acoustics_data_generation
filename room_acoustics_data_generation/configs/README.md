# Configs

- `data_debug.yaml`: small CPU-friendly sample counts for testing all notebooks.
- `data_paper_full.yaml`: paper-scale defaults, including 400,000 clean synthetic RIRs and the 7:2:1 split.
- `synthetic_clean.yaml`: baseline clean image-source data.
- `synthetic_semiblind.yaml`: geometry data with a fixed source-receiver relative vector.
- `synthetic_reflection.yaml`: six-wall reflection coefficient data.
- `synthetic_frequency_dependent.yaml`: full-band and Chebyshev-filtered sub-band data.
- `synthetic_averaging.yaml`: multiple independent RIRs per room.
- `synthetic_augmented_transfer.yaml`: transfer-learning transition data with noise, pulse, obstacle, and ARD-like augmentation.
- `synthetic_linking.yaml`: data linking sorted geometry dimensions with opposite-wall reflection-coefficient pairs.
- `real_but_reverbdb.yaml`: extraction, indexing, and preprocessing of BUT ReverbDB when the archive is present.

Every notebook can choose `RUN_MODE = "debug"` or `RUN_MODE = "paper_full"`; dataset-specific configs are merged with the corresponding mode config.
