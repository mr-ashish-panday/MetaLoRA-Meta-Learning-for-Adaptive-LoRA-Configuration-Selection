import torch
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
from transformers import AutoTokenizer
from typing import Dict, List, Tuple, Optional

class SST2Dataset(Dataset):
    """
    Stanford Sentiment Treebank Dataset for Phase 1
    Binary sentiment classification: positive (1) vs negative (0)
    """
    
    def __init__(self, 
                 split: str = "train",
                 tokenizer_name: str = "gpt2-medium",
                 max_length: int = 256,
                 cache_dir: Optional[str] = None):
        
        self.split = split
        self.max_length = max_length
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        # Load dataset from HuggingFace
        print(f"📊 Loading SST-2 {split} split...")
        self.dataset = load_dataset("sst2", split=split, cache_dir=cache_dir)
        
        print(f"✅ Loaded {len(self.dataset)} examples")
        
    def __len__(self) -> int:
        return len(self.dataset)
        
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get tokenized example"""
        example = self.dataset[idx]
        
        # Tokenize text
        encoding = self.tokenizer(
            example["sentence"],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": torch.tensor(example["label"], dtype=torch.long)
        }

class SST2DataModule:
    """
    Complete data loading setup for SST-2
    """
    
    def __init__(self,
                 tokenizer_name: str = "gpt2-medium",
                 max_length: int = 256,
                 batch_size: int = 8,
                 num_workers: int = 2):
        
        self.tokenizer_name = tokenizer_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.num_workers = num_workers
        
        self.train_dataset = None
        self.val_dataset = None
        
    def setup(self):
        """Initialize all datasets"""
        self.train_dataset = SST2Dataset(
            split="train",
            tokenizer_name=self.tokenizer_name,
            max_length=self.max_length
        )
        
        self.val_dataset = SST2Dataset(
            split="validation", 
            tokenizer_name=self.tokenizer_name,
            max_length=self.max_length
        )
        
        print("✅ All SST-2 datasets loaded")
        
    def train_dataloader(self) -> DataLoader:
        """Get training DataLoader"""
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True
        )
        
    def val_dataloader(self) -> DataLoader:
        """Get validation DataLoader"""
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
        
    def get_dataset_info(self) -> Dict[str, int]:
        """Get dataset statistics"""
        if self.train_dataset is None:
            self.setup()
            
        return {
            "train_size": len(self.train_dataset),
            "val_size": len(self.val_dataset),
            "num_classes": 2,
            "max_length": self.max_length,
            "batch_size": self.batch_size
        }
        
    def print_dataset_info(self):
        """Print dataset information"""
        info = self.get_dataset_info()
        
        print("📊 SST-2 DATASET INFO")
        print("=" * 25)
        print(f"Train samples: {info['train_size']:,}")
        print(f"Val samples: {info['val_size']:,}")
        print(f"Classes: {info['num_classes']} (negative=0, positive=1)")
        print(f"Max length: {info['max_length']}")
        print(f"Batch size: {info['batch_size']}")
        print("=" * 25)

if __name__ == "__main__":
    # Test SST-2 data loading
    data_module = SST2DataModule(
        tokenizer_name="gpt2-medium",
        batch_size=4,
        max_length=128
    )
    
    data_module.setup()
    data_module.print_dataset_info()
    
    print("✅ Phase 1 Data Loading Ready!")
