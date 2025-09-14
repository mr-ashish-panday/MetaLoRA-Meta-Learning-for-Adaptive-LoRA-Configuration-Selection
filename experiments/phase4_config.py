class CFG:
    # Model architecture
    embedding_dim = 256              # Input dimension (same as Phase 3 task embedding size)
    rank_embed_dim = 32              # Embedding dimension for LoRA ranks
    module_embed_dim = 32            # Embedding dimension for LoRA modules
    hidden_dims = [512, 512, 256]    # Hidden layers of the transformer controller
    num_transformer_layers = 4       # Number of transformer layers
    num_heads = 8                    # Multi-head attention heads
    dropout = 0.2
    
    # Training
    learning_rate = 3e-4
    batch_size = 64
    num_epochs = 200
    patience = 10
    cv_folds = 4
    
    # Data paths
    phase3_embeddings_path = 'phase3_outputs/phase3_meta_embeddings.npy'  # Save from Phase 3
    phase2_results_path = 'results/phase2_sensitivity_20250906_114818.json'
    
    # LoRA config space (ranks and modules)
    ranks = [1, 2, 4, 8, 16, 32]
    modules = ['attention_only', 'ffn_only', 'both']
    
    # Device and output
    device = 'cuda'
    output_dir = 'phase4_outputs'
