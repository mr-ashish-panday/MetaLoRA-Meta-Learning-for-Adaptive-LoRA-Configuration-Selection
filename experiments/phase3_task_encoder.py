import os, sys, json
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.decomposition import PCA
from transformers import AutoTokenizer
import matplotlib.pyplot as plt

# Ensure experiments directory is on Python path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from phase3_config import CFG

os.makedirs(CFG.output_dir, exist_ok=True)
os.makedirs("models", exist_ok=True)

class TaskFeatureExtractor:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(CFG.tokenizer_name)
        if not self.tokenizer.pad_token:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def extract_all_features(self, dataset):
        import numpy as _np
        n = min(len(dataset), CFG.max_samples)
        idx = _np.random.choice(len(dataset), n, replace=False)
        texts, labels = [], []
        for i in idx:
            item = dataset[int(i)]
            text = item.get("sentence", item.get("text", ""))
            texts.append(text)
            lbl = item.get("label", item.get("labels", 0))
            labels.append(lbl)
        toks = [self.tokenizer.encode(t) for t in texts]
        lengths = [len(t) for t in toks]
        uniq = [len(set(t)) for t in toks]
        counts = _np.bincount(labels)
        feats = {
            "dataset_size": len(dataset),
            "avg_length": float(_np.mean(lengths)),
            "std_length": float(_np.std(lengths)),
            "vocab_diversity": float(_np.mean(_np.array(uniq)/_np.array(lengths))),
            "num_classes": int(len(counts)),
            "label_entropy": float(-_np.sum((counts/len(labels))*_np.log2(counts/len(labels)+1e-9))),
        }
        return feats

class TaskEncoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        layers, prev = [], input_dim
        for h in CFG.hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(CFG.dropout)]
            prev = h
        layers += [nn.Linear(prev, CFG.embedding_dim)]
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x)

class TaskDataset(Dataset):
    def __init__(self, X, Y):
        self.X, self.Y = torch.FloatTensor(X), torch.FloatTensor(Y)
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.Y[i]

def load_phase2():
    with open(CFG.phase2_results_path) as f:
        data = json.load(f)
    return pd.DataFrame(data)

def extract_features_for_tasks():
    from datasets import load_dataset
    ext = TaskFeatureExtractor()
    features, targets = [], []
    df2 = load_phase2()
    for task in CFG.task_list:
        print(f"📊 Processing {task}...")
        ds = load_dataset("glue", task, split="train")
        feats = ext.extract_all_features(ds)
        perf = df2["best_val_accuracy"].values
        features.append([feats[k] for k in sorted(feats)])
        targets.append(perf)
        print(f"   Features: {list(feats.keys())}")
        print(f"   Values: {[f'{v:.3f}' if isinstance(v, float) else v for v in feats.values()]}")
    return np.array(features), np.vstack(targets)

def train_and_evaluate():
    print("🧠 PHASE 3: TASK ENCODER DEVELOPMENT")
    print("=" * 50)
    
    X, Y = extract_features_for_tasks()
    print(f"✅ Extracted features from {len(CFG.task_list)} tasks")
    print(f"   Feature matrix: {X.shape}")
    print(f"   Target matrix: {Y.shape}")
    
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    kf = KFold(n_splits=CFG.cv_folds, shuffle=True, random_state=42)
    all_embs = []
    
    print(f"🔄 Starting {CFG.cv_folds}-fold cross-validation...")
    
    for fold, (tr, va) in enumerate(kf.split(Xs)):
        print(f"\n📋 Fold {fold+1}/{CFG.cv_folds}")
        Xtr, Xva = Xs[tr], Xs[va]
        Ytr, Yva = Y[tr], Y[va]
        ds_tr = TaskDataset(Xtr, Ytr)
        ds_va = TaskDataset(Xva, Yva)
        dl_tr = DataLoader(ds_tr, batch_size=CFG.batch_size, shuffle=True)
        dl_va = DataLoader(ds_va, batch_size=CFG.batch_size)
        
        model = TaskEncoder(input_dim=X.shape[1]).to(CFG.device)
        head  = nn.Linear(CFG.embedding_dim, Y.shape[1]).to(CFG.device)
        opt   = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=CFG.learning_rate)
        lossf = nn.MSELoss()
        
        best_loss = float('inf')
        stagnant = 0
        
        for ep in range(CFG.num_epochs):
            model.train(); head.train()
            train_loss = 0
            for xb, yb in dl_tr:
                xb, yb = xb.to(CFG.device), yb.to(CFG.device)
                opt.zero_grad()
                emb = model(xb)
                loss = lossf(head(emb), yb)
                loss.backward(); opt.step()
                train_loss += loss.item()
            
            model.eval(); head.eval()
            val_loss = 0
            with torch.no_grad():
                for xb, yb in dl_va:
                    xb, yb = xb.to(CFG.device), yb.to(CFG.device)
                    emb = model(xb)
                    pred = head(emb)
                    val_loss += lossf(pred, yb).item()
            
            val_loss /= len(dl_va)
            train_loss /= len(dl_tr)
            
            if val_loss < best_loss:
                best_loss = val_loss
                stagnant = 0
                ckpt = {'model': model.state_dict(), 'head': head.state_dict(), 'scaler': scaler}
                torch.save(ckpt, f"models/phase3_fold{fold}_best.pth")
            else:
                stagnant += 1
                if stagnant >= CFG.patience:
                    print(f"   Early stopping at epoch {ep+1}")
                    break
                    
            if (ep + 1) % 50 == 0:
                print(f"   Epoch {ep+1}: Train={train_loss:.4f}, Val={val_loss:.4f}")
        
        print(f"   ✅ Best val loss: {best_loss:.4f}")
        all_embs.append(model(torch.FloatTensor(Xs).to(CFG.device)).cpu().detach().numpy())
    
    # Generate final embeddings and visualization
    print("\n📊 Generating final embeddings...")
    E = np.mean(np.stack(all_embs), axis=0)
    
    # Save the task embeddings for Phase 4
    import os
    np.save(os.path.join(CFG.output_dir, "phase3_meta_embeddings.npy"), E)

    pca = PCA(n_components=2).fit_transform(E)
    
    plt.figure(figsize=(8, 6))
    colors = ['red', 'blue', 'green', 'orange']
    for i, task in enumerate(CFG.task_list):
        plt.scatter(pca[i, 0], pca[i, 1], c=colors[i], s=100, label=task.upper(), alpha=0.8)
    plt.title("Task Embeddings (PCA Projection)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{CFG.output_dir}/embeddings_pca.png", dpi=300, bbox_inches='tight')
    
    # Save results
    results = {
        'experiment_name': f"phase3_task_encoder_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        'task_list': CFG.task_list,
        'embedding_dim': CFG.embedding_dim,
        'num_folds': CFG.cv_folds,
        'embeddings_shape': E.shape,
        'feature_names': sorted(['dataset_size', 'avg_length', 'std_length', 'vocab_diversity', 'num_classes', 'label_entropy'])
    }
    
    with open(f"{CFG.output_dir}/phase3_results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"✅ Phase 3 complete!")
    print(f"   📁 Models saved: models/phase3_fold*_best.pth")
    print(f"   📊 Visualization: {CFG.output_dir}/embeddings_pca.png")
    print(f"   📋 Results: {CFG.output_dir}/phase3_results.json")
    print(f"   🎯 Ready for Phase 4: Meta-Learning Controller")

if __name__ == "__main__":
    train_and_evaluate()
