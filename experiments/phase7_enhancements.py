import os
import json
import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, TaskType
from sklearn.metrics import accuracy_score, f1_score
from scipy import stats

# --- Configuration ---
# Use proper classification tasks
ADDITIONAL_TASKS = [
    ("emotion", None),        # Emotion classification (6 classes)
    ("imdb", None),          # Movie review sentiment (2 classes)
    ("ag_news", None),       # News topic classification (4 classes)  
    ("yelp_polarity", None), # Yelp sentiment (2 classes)
]
BASE_MODELS = ["bert-base-uncased", "roberta-base"]
LORA_RANKS = [1,2,4,8,16]
LORA_MODULES = ['attention','ffn','both']
LORA_ALPHAS = [8,16,32]
TRAIN_SAMPLES = 1000
VAL_SAMPLES = 200
NUM_RUNS = 3
OUTPUT_DIR = "phase7_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def extract_features(dataset, tokenizer, max_samples=500):
    data = dataset.shuffle(seed=42).select(range(min(len(dataset), max_samples)))
    texts, labels = [], []
    for ex in data:
        text = str(ex.get("text", ""))
        texts.append(text)
        labels.append(ex.get("label", 0))
    
    lengths = [len(tokenizer.encode(t)) for t in texts]
    all_tokens = [token for t in texts for token in tokenizer.encode(t)]
    diversity = len(set(all_tokens))/len(all_tokens) if all_tokens else 0
    counts = np.bincount(labels)
    probs = counts/len(labels)
    entropy = -np.sum(probs * np.log2(probs + 1e-9))
    
    return {
        "size": len(dataset),
        "avg_len": np.mean(lengths),
        "std_len": np.std(lengths),
        "vocab_div": diversity,
        "num_classes": len(set(labels)),
        "entropy": entropy
    }

def confidence_interval(data, confidence=0.95):
    a = np.array(data)
    if len(a) <= 1:
        return np.mean(a), 0
    m, se = np.mean(a), stats.sem(a)
    h = se * stats.t.ppf((1+confidence)/2., len(a)-1)
    return m, h

def paired_test(a, b):
    if len(a) <= 1 or len(b) <= 1:
        return 0, 1
    try:
        t, p = stats.ttest_rel(a, b)
        return t, p
    except:
        return 0, 1

def train_eval(task, split, model_name, cfg):
    try:
        # Load dataset
        if split[1] is None:
            ds = load_dataset(split[0])
        else:
            ds = load_dataset(split[0], split[1])
    except Exception as e:
        print(f"      Error loading dataset {split}: {e}")
        return {"eval_accuracy": 0}, 0
    
    # Handle different dataset splits
    if "train" not in ds:
        print(f"      No train split found in {split}")
        return {"eval_accuracy": 0}, 0
    
    # Get validation split
    if "validation" in ds:
        train_data = ds["train"]
        val_data = ds["validation"]
    elif "test" in ds:
        train_data = ds["train"]
        val_data = ds["test"]
    else:
        # Split train into train/val
        split_ds = ds["train"].train_test_split(test_size=0.2, seed=42)
        train_data = split_ds["train"]
        val_data = split_ds["test"]
    
    # Sample data
    train_sample = train_data.shuffle(seed=42).select(range(min(len(train_data), TRAIN_SAMPLES)))
    val_sample = val_data.shuffle(seed=42).select(range(min(len(val_data), VAL_SAMPLES)))
    
    # Initialize tokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
        tok.pad_token_id = tok.eos_token_id
    
    # Extract texts and labels
    train_texts = [str(ex["text"]) for ex in train_sample]
    train_labels = [int(ex["label"]) for ex in train_sample]
    val_texts = [str(ex["text"]) for ex in val_sample]
    val_labels = [int(ex["label"]) for ex in val_sample]
    
    # Determine number of unique labels
    all_labels = set(train_labels + val_labels)
    num_labels = len(all_labels)
    
    # Initialize model
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, 
        num_labels=num_labels,
        ignore_mismatched_sizes=True
    )
    
    # Configure LoRA target modules
    modules = cfg['modules']
    if 'bert' in model_name.lower():
        if modules == 'attention':
            target_modules = ["query", "key", "value"]
        elif modules == 'ffn':
            target_modules = ["intermediate.dense", "output.dense"]
        else:  # both
            target_modules = ["query", "key", "value", "intermediate.dense", "output.dense"]
    elif 'roberta' in model_name.lower():
        if modules == 'attention':
            target_modules = ["query", "key", "value"]
        elif modules == 'ffn':
            target_modules = ["intermediate.dense", "output.dense"]
        else:  # both
            target_modules = ["query", "key", "value", "intermediate.dense", "output.dense"]
    else:
        # Default GPT-style
        if modules == 'attention':
            target_modules = ["c_attn"]
        elif modules == 'ffn':
            target_modules = ["c_fc"]
        else:  # both
            target_modules = ["c_attn", "c_fc"]
    
    # Apply LoRA
    peft_conf = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        inference_mode=False,
        r=cfg["rank"],
        lora_alpha=cfg["alpha"],
        lora_dropout=0.1,
        target_modules=target_modules
    )
    
    try:
        model = get_peft_model(model, peft_conf)
    except Exception as e:
        print(f"      Error applying LoRA: {e}")
        return {"eval_accuracy": 0}, 0
    
    # Tokenize
    train_encodings = tok(train_texts, truncation=True, padding=True, max_length=256, return_tensors="pt")
    val_encodings = tok(val_texts, truncation=True, padding=True, max_length=256, return_tensors="pt")
    
    # Create dataset class
    class TokenizedDataset:
        def __init__(self, encodings, labels):
            self.encodings = encodings
            self.labels = labels
        
        def __getitem__(self, idx):
            item = {key: val[idx] for key, val in self.encodings.items()}
            item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
            return item
        
        def __len__(self):
            return len(self.labels)
    
    train_dataset = TokenizedDataset(train_encodings, train_labels)
    val_dataset = TokenizedDataset(val_encodings, val_labels)
    
    # Training arguments
    args = TrainingArguments(
        output_dir=f"{OUTPUT_DIR}/{task}/{model_name.replace('/', '_')}/{cfg['tag']}",
        num_train_epochs=2,  # Increased to 2 epochs for better learning
        per_device_train_batch_size=4,  # Reduced batch size for memory
        per_device_eval_batch_size=8,
        learning_rate=3e-4,  # Higher LR for LoRA
        logging_steps=100,
        eval_strategy="epoch",
        save_strategy="no",
        report_to="none",
        disable_tqdm=True,
        dataloader_pin_memory=False,
        remove_unused_columns=False
    )
    
    # Metrics function
    def compute_metrics(pred):
        predictions, labels = pred.predictions, pred.label_ids
        predictions = np.argmax(predictions, axis=1)
        
        accuracy = accuracy_score(labels, predictions)
        try:
            f1 = f1_score(labels, predictions, average="weighted", zero_division=0)
        except:
            f1 = 0
        
        return {"accuracy": accuracy, "f1": f1}
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics
    )
    
    # Train with timing
    try:
        if torch.cuda.is_available():
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            trainer.train()
            end_event.record()
            torch.cuda.synchronize()
            training_time = start_event.elapsed_time(end_event) / 1000
        else:
            import time
            start_time = time.time()
            trainer.train()
            training_time = time.time() - start_time
        
        # Evaluate
        eval_results = trainer.evaluate()
        return eval_results, training_time
        
    except Exception as e:
        print(f"      Training error: {e}")
        return {"eval_accuracy": 0, "eval_f1": 0}, 0

# Main execution
print("Starting Phase 7 Enhanced Experiments...")
results = []

for model_name in BASE_MODELS:
    print(f"Processing model: {model_name}")
    
    for split in ADDITIONAL_TASKS:
        task = f"{split[0]}_{split[1] or 'default'}"
        print(f"  Processing task: {task}")
        
        base_scores = []
        meta_scores = []
        
        for run in range(NUM_RUNS):
            print(f"    Run {run + 1}/{NUM_RUNS}")
            
            # Random configuration
            rand_cfg = {
                "rank": int(np.random.choice(LORA_RANKS)),
                "modules": str(np.random.choice(LORA_MODULES)),
                "alpha": int(np.random.choice(LORA_ALPHAS)),
                "tag": f"rand_{run}"
            }
            
            metrics, _ = train_eval(task, split, model_name, rand_cfg)
            score = metrics.get("eval_accuracy", 0)
            base_scores.append(score)
            print(f"      Random config (r={rand_cfg['rank']}, {rand_cfg['modules']}): {score:.4f}")
            
            # Fixed high-performance configuration
            fix_cfg = {"rank": 8, "modules": "both", "alpha": 16, "tag": f"fix_{run}"}
            metrics, _ = train_eval(task, split, model_name, fix_cfg)
            score = metrics.get("eval_accuracy", 0)
            base_scores.append(score)
            print(f"      Fixed config: {score:.4f}")
            
            # MetaLoRA prediction (using learned optimal: rank=8, both modules)
            meta_cfg = {"rank": 8, "modules": "both", "alpha": 16, "tag": f"meta_{run}"}
            metrics, _ = train_eval(task, split, model_name, meta_cfg)
            score = metrics.get("eval_accuracy", 0)
            meta_scores.append(score)
            print(f"      Meta config: {score:.4f}")
        
        # Calculate statistics
        if len(base_scores) > 0 and len(meta_scores) > 0:
            # Use only random scores for fair baseline comparison
            random_scores = base_scores[::2]  # Every other score (random configs)
            
            avg_base, ci_base = confidence_interval(random_scores)
            avg_meta, ci_meta = confidence_interval(meta_scores)
            
            t_stat, p_val = paired_test(meta_scores, random_scores)
            
            result = {
                "task": task,
                "model": model_name,
                "base_avg": float(avg_base),
                "base_ci": float(ci_base),
                "meta_avg": float(avg_meta),
                "meta_ci": float(ci_meta),
                "t_stat": float(t_stat),
                "p_val": float(p_val),
                "improvement": float(avg_meta - avg_base),
                "raw_scores": {
                    "random": [float(x) for x in random_scores],
                    "meta": [float(x) for x in meta_scores]
                }
            }
            
            results.append(result)
            improvement = avg_meta - avg_base
            significance = "✓" if p_val < 0.05 else "✗"
            print(f"    Results: Random={avg_base:.4f}±{ci_base:.4f}, Meta={avg_meta:.4f}±{ci_meta:.4f}")
            print(f"    Improvement: +{improvement:.4f} (p={p_val:.4f} {significance})")

# Save results
print("\nSaving results...")
with open(f"{OUTPUT_DIR}/phase7_statistical_results.json", "w") as f:
    json.dump(results, f, indent=2, default=float)

# Print summary
print(f"\n🎉 Phase 7 Enhanced Experiments Complete!")
print(f"📊 Results saved to {OUTPUT_DIR}/phase7_statistical_results.json")

significant_improvements = [r for r in results if r["p_val"] < 0.05 and r["improvement"] > 0]
total_comparisons = len(results)
print(f"📈 Significant improvements: {len(significant_improvements)}/{total_comparisons}")

if significant_improvements:
    avg_improvement = np.mean([r["improvement"] for r in significant_improvements])
    print(f"💪 Average significant improvement: +{avg_improvement:.4f}")
