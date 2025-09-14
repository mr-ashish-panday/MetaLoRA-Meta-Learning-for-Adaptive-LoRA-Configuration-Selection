import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import LoraConfig, get_peft_model, TaskType
from typing import Dict, Any, Optional
import logging

class BasicLoRAModel:
    """
    Basic LoRA implementation for Phase 1 baseline
    Focus: Get GPT-2 + LoRA working on SST-2
    """
    
    def __init__(self, 
                 model_name: str = "gpt2-medium",
                 lora_rank: int = 8,
                 lora_alpha: int = 32,
                 target_modules: list = None,
                 num_labels: int = 2):
        
        self.model_name = model_name
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.num_labels = num_labels
        
        if target_modules is None:
            target_modules = ["c_attn"]
        self.target_modules = target_modules
        
        self.tokenizer = None
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self._setup_model()
        
    def _setup_model(self):
        """Load and configure model with LoRA"""
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        # Load base model for classification
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=self.num_labels,
            pad_token_id=self.tokenizer.eos_token_id
        )
        
        # Configure LoRA
        lora_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=self.lora_rank,
            lora_alpha=self.lora_alpha,
            target_modules=self.target_modules,
            lora_dropout=0.1,
            bias="none"
        )
        
        # Apply LoRA to model
        self.model = get_peft_model(self.model, lora_config)
        self.model.to(self.device)
        
        print(f"✅ Model setup complete: {self.model_name}")
        
    def get_trainable_params(self) -> Dict[str, int]:
        """Get count of trainable parameters"""
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        
        return {
            "trainable": trainable,
            "total": total,
            "percentage": 100 * trainable / total
        }
        
    def print_model_info(self):
        """Print model configuration info"""
        params = self.get_trainable_params()
        
        print("🤖 MODEL CONFIGURATION")
        print("=" * 30)
        print(f"Base Model: {self.model_name}")
        print(f"LoRA Rank: {self.lora_rank}")
        print(f"Target Modules: {self.target_modules}")
        print(f"Trainable Params: {params['trainable']:,}")
        print(f"Total Params: {params['total']:,}")
        print(f"Trainable %: {params['percentage']:.2f}%")
        print(f"Device: {self.device}")
        print("=" * 30)

if __name__ == "__main__":
    # Test basic LoRA setup
    model = BasicLoRAModel(
        model_name="gpt2-medium",
        lora_rank=8,
        target_modules=["c_attn"]
    )
    
    model.print_model_info()
    print("✅ Phase 1 Model Ready!")
