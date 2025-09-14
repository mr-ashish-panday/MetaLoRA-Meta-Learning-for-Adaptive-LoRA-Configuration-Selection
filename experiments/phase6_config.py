class CFG:
    # Model paths from previous phases
    task_encoder_path = "models/phase3_fold0_best.pth"
    meta_controller_path = "models/phase5_meta_controller_best.pth"
    phase2_results_path = "results/phase2_sensitivity_20250906_114818.json"
    
    # Test tasks for end-to-end evaluation
    test_tasks = [
        ("glue", "cola"),      # Linguistic acceptability
        ("glue", "mrpc"),      # Paraphrase detection  
        ("glue", "stsb"),     # Semantic similarity
        ("glue", "qqp"),       # Question pairs
    ]
    
    # LoRA training config
    base_model = "gpt2-medium"
    max_length = 256
    train_samples = 1000    # Per task for efficiency
    val_samples = 200
    test_samples = 200
    
    # LoRA parameters (will be set by meta-controller)
    lora_rank_options = [1, 2, 4, 8, 16]
    lora_alpha = 16
    lora_dropout = 0.1
    target_modules = ["c_attn", "c_proj"]
    
    # Training
    learning_rate = 5e-4
    num_epochs = 1
    batch_size = 2
    warmup_steps = 100
    
    # Evaluation
    num_runs = 3  # Multiple runs for statistical significance
    
    # Device & outputs
    device = "cuda"
    output_dir = "phase6_outputs"
    results_file = "phase6_end_to_end_results.json"
