class CFG:
    # Task encoder model path (from Phase 3)
    task_encoder_path = "models/phase3_fold0_best.pth"
    
    # Phase 2 results
    phase2_results_path = "results/phase2_sensitivity_20250906_114818.json"
    
    # Meta-controller architecture
    task_embedding_dim = 256
    hidden_dims = [512, 256, 128]
    output_dim = 16  # Corrected: Match actual Phase 2 configurations
    dropout = 0.3
    
    # Training
    learning_rate = 1e-3
    batch_size = 16
    num_epochs = 500
    patience = 20
    
    # Data augmentation
    noise_std = 0.1
    augment_factor = 10
    
    # Evaluation
    test_split = 0.2
    
    # Device & outputs
    device = "cuda"
    output_dir = "phase5_outputs"
    model_save_path = "models/phase5_meta_controller_best.pth"
