# Comprehensive fix for padding token issue
with open('experiments/phase6_end_to_end.py', 'r') as f:
    content = f.read()

# Replace the entire TaskDataset class with a fixed version
old_dataset_class = '''class TaskDataset(Dataset):
    """Dataset wrapper for LoRA fine-tuning"""
    def __init__(self, texts, labels, tokenizer, max_length=256):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }'''

new_dataset_class = '''class TaskDataset(Dataset):
    """Dataset wrapper for LoRA fine-tuning"""
    def __init__(self, texts, labels, tokenizer, max_length=256):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # Ensure padding token is set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding=False,  # Don't pad here, let DataCollator handle it
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long if not isinstance(self.labels[idx], float) else torch.float)
        }'''

content = content.replace(old_dataset_class, new_dataset_class)

# Also fix the tokenizer initialization in __init__
content = content.replace(
    '''if self.tokenizer.pad_token is None:
            self.tokenizer.pad_special_tokens({'pad_token': '<|pad|>'})''',
    '''if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id'''
)

with open('experiments/phase6_end_to_end.py', 'w') as f:
    f.write(content)

print("✅ Comprehensive padding fix applied!")
