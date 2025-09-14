class CFG:
    # Feature extraction
    tokenizer_name = "sentence-transformers/all-MiniLM-L6-v2"
    max_samples = 2000
    task_list = ["sst2", "mnli", "qnli", "rte"]

    # Phase 2 results
    phase2_results_path = "results/phase2_sensitivity_20250906_114818.json"

    # Encoder architecture
    embedding_dim = 256
    hidden_dims = [512, 512, 256]
    dropout = 0.2

    # Training
    learning_rate = 5e-4
    batch_size = 64
    num_epochs = 200
    patience = 10
    cv_folds = 4   # Fixed: ≤ number of tasks

    # Device & outputs
    device = "cuda"
    output_dir = "phase3_outputs"
