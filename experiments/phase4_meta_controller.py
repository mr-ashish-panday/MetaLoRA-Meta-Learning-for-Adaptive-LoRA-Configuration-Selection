import os, sys, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import top_k_accuracy_score, ndcg_score
import matplotlib.pyplot as plt
from phase4_config import CFG

os.makedirs(CFG.output_dir, exist_ok=True)
os.makedirs('models', exist_ok=True)

# LoRA Config Space Embeddings
class LoRAConfigEmbedder(nn.Module):
    def __init__(self):
        super().__init__()
        self.rank_embedding = nn.Embedding(len(CFG.ranks), CFG.rank_embed_dim)
        self.module_embedding = nn.Embedding(len(CFG.modules), CFG.module_embed_dim)
        self.output_dim = CFG.rank_embed_dim + CFG.module_embed_dim
    
    def forward(self, rank_idx, module_idx):
        r_emb = self.rank_embedding(rank_idx)
        m_emb = self.module_embedding(module_idx)
        return torch.cat([r_emb, m_emb], dim=-1)

# Transformer-based Meta-Controller
class MetaController(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.config_embedder = LoRAConfigEmbedder()
        self.input_dim = input_dim
        self.hidden_dims = CFG.hidden_dims
        
        # Transformer Encoder Layer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=input_dim + self.config_embedder.output_dim,
            nhead=CFG.num_heads,
            dropout=CFG.dropout,
            dim_feedforward=512,
            activation='relu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=CFG.num_transformer_layers)
        
        # Prediction head
        self.predictor = nn.Linear(input_dim + self.config_embedder.output_dim, 1)
    
    def forward(self, task_embedding, rank_idx, module_idx):
        batch_size, config_count = rank_idx.shape[0], rank_idx.shape[1]
        # Expand task embedding for each config
        task_expanded = task_embedding.unsqueeze(1).expand(-1, config_count, -1)  # (batch, config, dim)
        
        # Get LoRA config embeddings
        rank_embs = self.config_embedder.rank_embedding(rank_idx)     # (batch, config, rank_dim)
        module_embs = self.config_embedder.module_embedding(module_idx) # (batch, config, mod_dim)
        config_emb = torch.cat([rank_embs, module_embs], dim=-1)      # (batch, config, sum_dim)
        
        # Combine
        controller_input = torch.cat([task_expanded, config_emb], dim=-1).permute(1, 0, 2)  # (config, batch, dim)
        
        # Apply Transformer
        transformer_out = self.transformer(controller_input)  # (config, batch, dim)
        
        # Prediction: flatten back and predict scores per config
        scores = self.predictor(transformer_out).squeeze(-1).permute(1, 0)  # (batch, config)
        return scores

# Dataset for Phase 4 training
class MetaControllerDataset(Dataset):
    def __init__(self, task_embeddings, scores):
        self.task_embeddings = torch.FloatTensor(task_embeddings)
        self.scores = torch.FloatTensor(scores)
    
    def __len__(self):
        return self.task_embeddings.size(0)
    
    def __getitem__(self, idx):
        return self.task_embeddings[idx], self.scores[idx]

def load_phase2_results():
    with open(CFG.phase2_results_path) as f:
        data = json.load(f)
    # Format data into scores vector aligned with config space
    df = pd.DataFrame(data)
    # Sort configurations by rank, module to ensure consistent order
    df['rank_idx'] = df['rank'].apply(lambda x: CFG.ranks.index(x))
    df['module_idx'] = df['config_name'].apply(lambda x: CFG.modules.index(x))
    df = df.sort_values(['rank_idx', 'module_idx']).reset_index(drop=True)
    
    # Return config score vector per config index
    return df['best_val_accuracy'].values, df[['rank_idx', 'module_idx']].values

def prepare_data():
    # Load task embeddings saved from Phase 3
    embeddings = np.load(CFG.phase3_embeddings_path)  # Shape: (num_tasks, embedding_dim)
    
    # Load Phase 2 results (config performance vector and config indices)
    scores_vec, config_indices = load_phase2_results()  # scores_vec shape: (num_configs, )
    
    # For each task, scores vector is the same Phase 2 config performance repeated
    # Assuming Phase 2 config scores generalize across tasks here
    # For better realism: align task embeddings and LoRA performances as in your dataset
    
    # Expand scores and config indices to batch
    scores = np.repeat([scores_vec], embeddings.shape[0], axis=0)
    
    # Convert config indices to tensors for embedding lookup
    rank_idx = torch.LongTensor(config_indices[:,0])
    mod_idx = torch.LongTensor(config_indices[:,1])
    
    return embeddings, scores, rank_idx, mod_idx

def train():
    print('Loading data...')
    embeddings, scores, rank_idx, mod_idx = prepare_data()
    
    dataset = MetaControllerDataset(embeddings, scores)
    train_loader = DataLoader(dataset, batch_size=CFG.batch_size, shuffle=True)
    
    model = MetaController(input_dim=CFG.embedding_dim).to(CFG.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=CFG.learning_rate)
    criterion = nn.MSELoss()
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(CFG.num_epochs):
        model.train()
        total_loss = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(CFG.device), y_batch.to(CFG.device)
            
            batch_size = X_batch.shape[0]
            config_count = len(CFG.ranks) * len(CFG.modules)
            
            # Prepare batched config indices
            rank_i = rank_idx.unsqueeze(0).expand(batch_size, -1).to(CFG.device)
            mod_i = mod_idx.unsqueeze(0).expand(batch_size, -1).to(CFG.device)
            
            optimizer.zero_grad()
            pred_scores = model(X_batch, rank_i, mod_i)
            loss = criterion(pred_scores, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        print(f'Epoch {epoch+1}/{CFG.num_epochs}, Train Loss: {avg_loss:.4f}')
        
        # Implement your validation and early stopping here (omitted for brevity)
    
    # Save best model
    torch.save(model.state_dict(), os.path.join(CFG.output_dir, 'meta_controller_best.pth'))
    print('Training complete. Model saved.')

if __name__ == '__main__':
    train()
