import sys
import os
sys.path.append('src')

import torch
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
import json
from datetime import datetime
from typing import Dict, List

# Import our Phase 1 components
from models.base_lora import BasicLoRAModel
from data.sst2_loader import SST2DataModule

class Phase1Trainer:
    """
    Training pipeline for Phase 1: Basic LoRA on SST-2
    """
    
    def __init__(self,
                 model_name: str = "gpt2-medium",
                 lora_rank: int = 8,
                 batch_size: int = 8,
                 learning_rate: float = 5e-5,
                 num_epochs: int = 3,
                 max_length: int = 256):
        
        self.model_name = model_name
        self.lora_rank = lora_rank
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.max_length = max_length
        
        # Create experiment name with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.experiment_name = f"phase1_lora_r{lora_rank}_{timestamp}"
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Results tracking
        self.train_losses = []
        self.val_accuracies = []
        self.best_val_accuracy = 0.0
        
    def setup_experiment(self):
        """Initialize model, data, optimizer"""
        print("🚀 Setting up Phase 1 experiment...")
        
        # Setup model
        self.model = BasicLoRAModel(
            model_name=self.model_name,
            lora_rank=self.lora_rank,
            num_labels=2
        )
        
        # Setup data
        self.data_module = SST2DataModule(
            tokenizer_name=self.model_name,
            max_length=self.max_length,
            batch_size=self.batch_size
        )
        self.data_module.setup()
        
        # Setup optimizer
        self.optimizer = AdamW(
            self.model.model.parameters(),
            lr=self.learning_rate,
            weight_decay=0.01
        )
        
        # Setup scheduler
        total_steps = len(self.data_module.train_dataloader()) * self.num_epochs
        warmup_steps = int(total_steps * 0.1)
        
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        self._print_experiment_info()
        print("✅ Phase 1 setup complete!")
        
    def _print_experiment_info(self):
        """Print experiment configuration"""
        print("🧪 PHASE 1 EXPERIMENT CONFIG")
        print("=" * 35)
        print(f"Experiment: {self.experiment_name}")
        print(f"Model: {self.model_name}")
        print(f"LoRA Rank: {self.lora_rank}")
        print(f"Batch Size: {self.batch_size}")
        print(f"Learning Rate: {self.learning_rate}")
        print(f"Epochs: {self.num_epochs}")
        print(f"Device: {self.device}")
        
        params = self.model.get_trainable_params()
        print(f"Trainable Parameters: {params['trainable']:,} ({params['percentage']:.2f}%)")
        
        data_info = self.data_module.get_dataset_info()
        print(f"Train Samples: {data_info['train_size']:,}")
        print(f"Val Samples: {data_info['val_size']:,}")
        print("=" * 35)
        
    def train_epoch(self, epoch: int) -> float:
        """Train for one epoch"""
        self.model.model.train()
        total_loss = 0
        train_loader = self.data_module.train_dataloader()
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.num_epochs}")
        
        for batch in pbar:
            # Move batch to device
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)
            
            # Forward pass
            outputs = self.model.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = outputs.loss
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.model.parameters(), 1.0)
            self.optimizer.step()
            self.scheduler.step()
            
            total_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
            
        avg_loss = total_loss / len(train_loader)
        return avg_loss
        
    def evaluate(self) -> Dict[str, float]:
        """Evaluate on validation set"""
        self.model.model.eval()
        total_correct = 0
        total_samples = 0
        total_loss = 0
        
        val_loader = self.data_module.val_dataloader()
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Evaluating"):
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)
                
                outputs = self.model.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs.loss
                logits = outputs.logits
                
                predictions = torch.argmax(logits, dim=-1)
                correct = (predictions == labels).sum().item()
                
                total_correct += correct
                total_samples += labels.size(0)
                total_loss += loss.item()
                
        accuracy = total_correct / total_samples
        avg_loss = total_loss / len(val_loader)
        
        return {"accuracy": accuracy, "loss": avg_loss}
        
    def train(self) -> Dict[str, List[float]]:
        """Full training loop"""
        print("🏋️ Starting Phase 1 training...")
        
        for epoch in range(self.num_epochs):
            # Train epoch
            train_loss = self.train_epoch(epoch)
            self.train_losses.append(train_loss)
            
            # Evaluate
            val_results = self.evaluate()
            val_accuracy = val_results["accuracy"]
            self.val_accuracies.append(val_accuracy)
            
            print(f"Epoch {epoch+1}: Train Loss={train_loss:.4f}, Val Acc={val_accuracy:.4f}")
            
            # Save best model
            if val_accuracy > self.best_val_accuracy:
                self.best_val_accuracy = val_accuracy
                self.save_model()
                print(f"💾 New best model saved (accuracy: {val_accuracy:.4f})")
                
        print("✅ Phase 1 training complete!")
        print(f"🏆 Best validation accuracy: {self.best_val_accuracy:.4f}")
        
        return {
            "train_losses": self.train_losses,
            "val_accuracies": self.val_accuracies,
            "best_val_accuracy": self.best_val_accuracy
        }
        
    def save_model(self):
        """Save the best model"""
        save_dir = f"models/{self.experiment_name}"
        os.makedirs(save_dir, exist_ok=True)
        self.model.model.save_pretrained(save_dir)
        
    def save_results(self, results: Dict):
        """Save experiment results"""
        results_file = f"results/{self.experiment_name}.json"
        
        config = {
            "model_name": self.model_name,
            "lora_rank": self.lora_rank,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "num_epochs": self.num_epochs,
            "max_length": self.max_length
        }
        
        results["config"] = config
        
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
            
        print(f"📊 Results saved to {results_file}")

def run_phase1_experiment():
    """Main function to run Phase 1 experiment"""
    
    trainer = Phase1Trainer(
        model_name="gpt2-medium", 
        lora_rank=8,
        batch_size=8,
        learning_rate=5e-5,
        num_epochs=3,
        max_length=256
    )
    
    # Setup and train
    trainer.setup_experiment()
    results = trainer.train()
    trainer.save_results(results)
    
    print("🎉 PHASE 1 COMPLETE!")
    print(f"🏆 Best accuracy: {results['best_val_accuracy']:.4f}")
    print("📋 Next: Phase 2 - LoRA sensitivity analysis")

if __name__ == "__main__":
    run_phase1_experiment()
