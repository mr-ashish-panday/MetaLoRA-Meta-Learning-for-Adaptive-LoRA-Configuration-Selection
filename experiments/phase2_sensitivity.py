# MetaLoRA Phase 2: LoRA Sensitivity Analysis (Fixed for OOM)
# File: experiments/phase2_sensitivity.py

import sys
import os
sys.path.append('src')

import torch
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from itertools import product
from typing import Dict, List, Tuple

# Import our Phase 1 components
from models.base_lora import BasicLoRAModel
from data.sst2_loader import SST2DataModule

class Phase2SensitivityAnalyzer:
    """
    Phase 2: Systematic LoRA sensitivity analysis with OOM handling
    Goal: Show how much performance varies with rank and position choices
    """
    
    def __init__(self,
                 model_name: str = "gpt2-medium",
                 batch_size: int = 8,
                 learning_rate: float = 5e-5,
                 num_epochs: int = 2,
                 max_length: int = 256):
        
        self.model_name = model_name
        self.original_batch_size = batch_size
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.max_length = max_length
        
        # Configuration space to explore
        self.ranks = [1, 2, 4, 8, 16, 32]
        self.target_modules_configs = {
            "attention_only": ["c_attn"],
            "ffn_only": ["c_proj", "c_fc"], 
            "both": ["c_attn", "c_proj", "c_fc"]
        }
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Results storage
        self.results = []
        self.experiment_name = f"phase2_sensitivity_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        print("🧪 PHASE 2: LORA SENSITIVITY ANALYSIS (OOM Fixed)")
        print("=" * 50)
        print(f"Model: {self.model_name}")
        print(f"Ranks to test: {self.ranks}")
        print(f"Position configs: {list(self.target_modules_configs.keys())}")
        print(f"Total experiments: {len(self.ranks) * len(self.target_modules_configs)}")
        print(f"Device: {self.device}")
        print("=" * 50)
        
    def train_single_config(self, rank: int, target_modules: List[str], config_name: str) -> Dict:
        """Train a single LoRA configuration with automatic OOM retry"""
        
        # Try different batch sizes on OOM
        for batch_size in [self.original_batch_size, max(1, self.original_batch_size//2), max(1, self.original_batch_size//4)]:
            try:
                print(f"\n🏋️ Training: Rank={rank}, Modules={config_name}, Batch={batch_size}")
                
                # Clear GPU memory
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                return self._train_with_config(rank, target_modules, config_name, batch_size)
                
            except RuntimeError as e:
                if 'out of memory' in str(e).lower():
                    print(f"⚠️ OOM at batch size {batch_size}, trying smaller batch...")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    continue
                else:
                    raise e
                    
        # If all batch sizes fail
        print(f"❌ OOM at all batch sizes for Rank={rank}, Modules={config_name}")
        return {
            "rank": rank,
            "target_modules": target_modules,
            "config_name": config_name,
            "best_val_accuracy": 0.0,  # Failed config
            "final_val_accuracy": 0.0,
            "train_losses": [],
            "val_accuracies": [],
            "trainable_params": 0,
            "total_params": 0,
            "trainable_percentage": 0.0,
            "failed": True,
            "failure_reason": "OOM"
        }
        
    def _train_with_config(self, rank: int, target_modules: List[str], config_name: str, batch_size: int) -> Dict:
        """Actual training loop with specified batch size"""
        
        # Setup data with specific batch size
        data_module = SST2DataModule(
            tokenizer_name=self.model_name,
            max_length=self.max_length,
            batch_size=batch_size
        )
        data_module.setup()
        
        # Create model with this configuration
        model = BasicLoRAModel(
            model_name=self.model_name,
            lora_rank=rank,
            target_modules=target_modules,
            num_labels=2
        )
        
        # Setup optimizer
        optimizer = AdamW(
            model.model.parameters(),
            lr=self.learning_rate,
            weight_decay=0.01
        )
        
        # Setup scheduler
        total_steps = len(data_module.train_dataloader()) * self.num_epochs
        warmup_steps = int(total_steps * 0.1)
        
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        # Training loop
        train_losses = []
        val_accuracies = []
        best_val_accuracy = 0.0
        
        for epoch in range(self.num_epochs):
            # Train epoch
            model.model.train()
            total_loss = 0
            train_loader = data_module.train_dataloader()
            
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.num_epochs}")
            
            for batch in pbar:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)
                
                outputs = model.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs.loss
                
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                
                total_loss += loss.item()
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})
                
            avg_train_loss = total_loss / len(train_loader)
            train_losses.append(avg_train_loss)
            
            # Evaluate
            val_accuracy = self._evaluate_model(model, data_module)
            val_accuracies.append(val_accuracy)
            
            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                
            print(f"Epoch {epoch+1}: Train Loss={avg_train_loss:.4f}, Val Acc={val_accuracy:.4f}")
        
        # Get parameter count
        params = model.get_trainable_params()
        
        # Return results
        result = {
            "rank": rank,
            "target_modules": target_modules,
            "config_name": config_name,
            "best_val_accuracy": best_val_accuracy,
            "final_val_accuracy": val_accuracies[-1],
            "train_losses": train_losses,
            "val_accuracies": val_accuracies,
            "trainable_params": params["trainable"],
            "total_params": params["total"],
            "trainable_percentage": params["percentage"],
            "batch_size_used": batch_size,
            "failed": False
        }
        
        print(f"✅ Best accuracy: {best_val_accuracy:.4f}")
        return result
        
    def _evaluate_model(self, model, data_module) -> float:
        """Evaluate model on validation set"""
        model.model.eval()
        total_correct = 0
        total_samples = 0
        
        val_loader = data_module.val_dataloader()
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)
                
                outputs = model.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                logits = outputs.logits
                predictions = torch.argmax(logits, dim=-1)
                correct = (predictions == labels).sum().item()
                
                total_correct += correct
                total_samples += labels.size(0)
                
        accuracy = total_correct / total_samples
        return accuracy
        
    def run_sensitivity_analysis(self):
        """Run complete sensitivity analysis across all configurations"""
        
        print(f"\n🚀 Starting Phase 2 sensitivity analysis...")
        print(f"📊 Total configurations to test: {len(self.ranks) * len(self.target_modules_configs)}")
        
        config_count = 0
        total_configs = len(self.ranks) * len(self.target_modules_configs)
        
        # Test all combinations
        for rank in self.ranks:
            for config_name, target_modules in self.target_modules_configs.items():
                config_count += 1
                
                print(f"\n📋 Configuration {config_count}/{total_configs}")
                print(f"🔧 Rank: {rank}, Modules: {config_name}")
                
                try:
                    result = self.train_single_config(rank, target_modules, config_name)
                    self.results.append(result)
                    
                    # Save intermediate results
                    self._save_intermediate_results()
                    
                except Exception as e:
                    print(f"❌ Configuration failed: {e}")
                    # Add failed result
                    failed_result = {
                        "rank": rank,
                        "target_modules": target_modules,
                        "config_name": config_name,
                        "best_val_accuracy": 0.0,
                        "failed": True,
                        "failure_reason": str(e)
                    }
                    self.results.append(failed_result)
                    continue
                    
        print("✅ Phase 2 sensitivity analysis complete!")
        
    def _save_intermediate_results(self):
        """Save results after each configuration"""
        results_file = f"results/{self.experiment_name}.json"
        
        with open(results_file, 'w') as f:
            json.dump(self.results, f, indent=2)
            
    def analyze_results(self):
        """Analyze and visualize sensitivity results"""
        
        print("\n📊 ANALYZING SENSITIVITY RESULTS")
        print("=" * 40)
        
        # Filter out failed results for analysis
        successful_results = [r for r in self.results if not r.get('failed', False)]
        
        if not successful_results:
            print("❌ No successful results to analyze")
            return
            
        # Convert to DataFrame
        df = pd.DataFrame(successful_results)
        
        # Summary statistics
        print("\n🔍 SENSITIVITY SUMMARY:")
        print(f"Successful configs: {len(successful_results)}/{len(self.results)}")
        print(f"Best configuration: {df.loc[df['best_val_accuracy'].idxmax()]}")
        print(f"Worst configuration: {df.loc[df['best_val_accuracy'].idxmin()]}")
        print(f"Performance range: {df['best_val_accuracy'].max() - df['best_val_accuracy'].min():.4f}")
        print(f"Average accuracy: {df['best_val_accuracy'].mean():.4f} ± {df['best_val_accuracy'].std():.4f}")
        
        # By rank
        if len(df) > 0:
            print(f"\n📈 BY RANK:")
            rank_stats = df.groupby('rank')['best_val_accuracy'].agg(['mean', 'std', 'min', 'max'])
            print(rank_stats)
            
            # By position
            print(f"\n🎯 BY POSITION:")
            pos_stats = df.groupby('config_name')['best_val_accuracy'].agg(['mean', 'std', 'min', 'max'])
            print(pos_stats)
        
        # Save detailed analysis
        self._save_analysis(df)
        
    def _save_analysis(self, df: pd.DataFrame):
        """Save detailed analysis results"""
        
        analysis = {
            "summary_stats": {
                "total_configs": len(self.results),
                "successful_configs": len(df),
                "failed_configs": len(self.results) - len(df)
            },
            "all_results": self.results
        }
        
        if len(df) > 0:
            analysis["summary_stats"].update({
                "best_config": df.loc[df['best_val_accuracy'].idxmax()].to_dict(),
                "worst_config": df.loc[df['best_val_accuracy'].idxmin()].to_dict(),
                "performance_range": float(df['best_val_accuracy'].max() - df['best_val_accuracy'].min()),
                "mean_accuracy": float(df['best_val_accuracy'].mean()),
                "std_accuracy": float(df['best_val_accuracy'].std())
            })
            
            analysis["by_rank"] = df.groupby('rank')['best_val_accuracy'].agg(['mean', 'std', 'min', 'max']).to_dict()
            analysis["by_position"] = df.groupby('config_name')['best_val_accuracy'].agg(['mean', 'std', 'min', 'max']).to_dict()
        
        analysis_file = f"results/{self.experiment_name}_analysis.json"
        
        with open(analysis_file, 'w') as f:
            json.dump(analysis, f, indent=2)
            
        print(f"📈 Analysis saved to {analysis_file}")

def run_phase2_sensitivity():
    """Main function to run Phase 2 sensitivity analysis"""
    
    analyzer = Phase2SensitivityAnalyzer(
        model_name="gpt2-medium",
        batch_size=8,
        learning_rate=5e-5,
        num_epochs=2,
        max_length=256
    )
    
    # Run sensitivity analysis
    analyzer.run_sensitivity_analysis()
    
    # Analyze results
    analyzer.analyze_results()
    
    print("🎉 PHASE 2 COMPLETE!")
    print("📋 Next: Phase 3 - Task encoder implementation")

if __name__ == "__main__":
    run_phase2_sensitivity()
