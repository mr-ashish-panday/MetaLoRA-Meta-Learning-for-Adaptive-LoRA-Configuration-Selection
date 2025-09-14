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
from typing import Dict, List

# Import our Phase 1 components
from models.base_lora import BasicLoRAModel
from data.sst2_loader import SST2DataModule

class Phase2SensitivityAnalyzer:
    """
    Phase 2: Systematic LoRA sensitivity analysis
    Goal: Show how much performance varies with rank and position choices
    """
    
    def __init__(self,
                 model_name: str = "gpt2-medium",
                 batch_size: int = 8,
                 learning_rate: float = 5e-5,
                 num_epochs: int = 2,
                 max_length: int = 256):
        
        self.model_name = model_name
        self.batch_size = batch_size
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
        
        # Setup data (reuse for all experiments)
        self.data_module = SST2DataModule(
            tokenizer_name=self.model_name,
            max_length=self.max_length,
            batch_size=self.batch_size
        )
        self.data_module.setup()
        
        print("🧪 PHASE 2: LORA SENSITIVITY ANALYSIS")
        print("=" * 45)
        print(f"Model: {self.model_name}")
        print(f"Ranks to test: {self.ranks}")
        print(f"Position configs: {list(self.target_modules_configs.keys())}")
        print(f"Total experiments: {len(self.ranks) * len(self.target_modules_configs)}")
        print(f"Device: {self.device}")
        print("=" * 45)
        
    def train_single_config(self, rank: int, target_modules: List[str], config_name: str) -> Dict:
        """Train a single LoRA configuration and return results"""
        
        print(f"\n🏋️ Training: Rank={rank}, Modules={config_name}")
        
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
        total_steps = len(self.data_module.train_dataloader()) * self.num_epochs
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
            train_loader = self.data_module.train_dataloader()
            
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
            val_accuracy = self._evaluate_model(model)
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
            "trainable_percentage": params["percentage"]
        }
        
        print(f"✅ Best accuracy: {best_val_accuracy:.4f}")
        return result
        
    def _evaluate_model(self, model) -> float:
        """Evaluate model on validation set"""
        model.model.eval()
        total_correct = 0
        total_samples = 0
        
        val_loader = self.data_module.val_dataloader()
        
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
        
        # Convert to DataFrame
        df = pd.DataFrame(self.results)
        
        # Summary statistics
        print("\n🔍 SENSITIVITY SUMMARY:")
        best_idx = df['best_val_accuracy'].idxmax()
        worst_idx = df['best_val_accuracy'].idxmin()
        
        best_config = df.loc[best_idx]
        worst_config = df.loc[worst_idx]
        
        print(f"Best config: Rank={best_config['rank']}, Position={best_config['config_name']}, Acc={best_config['best_val_accuracy']:.4f}")
        print(f"Worst config: Rank={worst_config['rank']}, Position={worst_config['config_name']}, Acc={worst_config['best_val_accuracy']:.4f}")
        print(f"Performance range: {df['best_val_accuracy'].max() - df['best_val_accuracy'].min():.4f}")
        print(f"Average accuracy: {df['best_val_accuracy'].mean():.4f} ± {df['best_val_accuracy'].std():.4f}")
        
        # By rank
        print(f"\n📈 BY RANK:")
        rank_stats = df.groupby('rank')['best_val_accuracy'].agg(['mean', 'std', 'min', 'max'])
        print(rank_stats)
        
        # By position
        print(f"\n🎯 BY POSITION:")
        pos_stats = df.groupby('config_name')['best_val_accuracy'].agg(['mean', 'std', 'min', 'max'])
        print(pos_stats)
        
        # Create visualizations
        self._create_visualizations(df)
        
        # Save detailed analysis
        self._save_analysis(df)
        
    def _create_visualizations(self, df: pd.DataFrame):
        """Create sensitivity analysis visualizations"""
        
        plt.figure(figsize=(15, 10))
        
        # 1. Heatmap of rank vs position
        plt.subplot(2, 3, 1)
        pivot = df.pivot(index='rank', columns='config_name', values='best_val_accuracy')
        sns.heatmap(pivot, annot=True, fmt='.4f', cmap='viridis')
        plt.title('Accuracy by Rank and Position')
        plt.ylabel('LoRA Rank')
        plt.xlabel('Target Modules')
        
        # 2. Box plot by rank
        plt.subplot(2, 3, 2)
        sns.boxplot(data=df, x='rank', y='best_val_accuracy')
        plt.title('Accuracy Distribution by Rank')
        plt.ylabel('Validation Accuracy')
        plt.xlabel('LoRA Rank')
        
        # 3. Box plot by position
        plt.subplot(2, 3, 3)
        sns.boxplot(data=df, x='config_name', y='best_val_accuracy')
        plt.title('Accuracy Distribution by Position')
        plt.ylabel('Validation Accuracy')
        plt.xlabel('Target Modules')
        plt.xticks(rotation=45)
        
        # 4. Parameters vs Accuracy
        plt.subplot(2, 3, 4)
        plt.scatter(df['trainable_params'], df['best_val_accuracy'], 
                   c=df['rank'], cmap='viridis', alpha=0.7)
        plt.colorbar(label='LoRA Rank')
        plt.xlabel('Trainable Parameters')
        plt.ylabel('Validation Accuracy')
        plt.title('Parameters vs Accuracy')
        
        # 5. Rank vs Accuracy line plot
        plt.subplot(2, 3, 5)
        for config_name in df['config_name'].unique():
            config_data = df[df['config_name'] == config_name]
            plt.plot(config_data['rank'], config_data['best_val_accuracy'], 
                    marker='o', label=config_name)
        plt.xlabel('LoRA Rank')
        plt.ylabel('Validation Accuracy')
        plt.title('Accuracy vs Rank by Position')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 6. Efficiency frontier
        plt.subplot(2, 3, 6)
        colors = {'attention_only': 'red', 'ffn_only': 'blue', 'both': 'green'}
        for config_name in df['config_name'].unique():
            config_data = df[df['config_name'] == config_name]
            plt.scatter(config_data['trainable_percentage'], config_data['best_val_accuracy'], 
                       color=colors[config_name], label=config_name, alpha=0.7)
        plt.xlabel('Trainable Parameters (%)')
        plt.ylabel('Validation Accuracy')
        plt.title('Efficiency Frontier')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'results/{self.experiment_name}_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"📊 Visualizations saved to results/{self.experiment_name}_analysis.png")
        
    def _save_analysis(self, df: pd.DataFrame):
        """Save detailed analysis results"""
        
        best_idx = df['best_val_accuracy'].idxmax()
        worst_idx = df['best_val_accuracy'].idxmin()
        
        analysis = {
            "summary_stats": {
                "best_config": df.loc[best_idx].to_dict(),
                "worst_config": df.loc[worst_idx].to_dict(),
                "performance_range": float(df['best_val_accuracy'].max() - df['best_val_accuracy'].min()),
                "mean_accuracy": float(df['best_val_accuracy'].mean()),
                "std_accuracy": float(df['best_val_accuracy'].std())
            },
            "by_rank": df.groupby('rank')['best_val_accuracy'].agg(['mean', 'std', 'min', 'max']).to_dict(),
            "by_position": df.groupby('config_name')['best_val_accuracy'].agg(['mean', 'std', 'min', 'max']).to_dict(),
            "all_results": self.results
        }
        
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
