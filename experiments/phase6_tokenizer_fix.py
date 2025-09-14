# Apply comprehensive tokenizer fix
import re

with open('experiments/phase6_end_to_end.py', 'r') as f:
    content = f.read()

# Fix tokenizer initialization
content = re.sub(
    r'if self\.tokenizer\.pad_token is None:\s*self\.tokenizer\.pad_token = self\.tokenizer\.eos_token',
    '''if self.tokenizer.pad_token is None:
            self.tokenizer.add_special_tokens({'pad_token': '<|pad|>'})''',
    content
)

# Add report_to none in training args
content = re.sub(
    r'remove_unused_columns=False,',
    '''remove_unused_columns=False,
            report_to="none",''',
    content
)

# Also fix model resizing for added tokens
content = re.sub(
    r'model = get_peft_model\(model, peft_config\)',
    '''model.resize_token_embeddings(len(self.tokenizer))
        model = get_peft_model(model, peft_config)''',
    content
)

with open('experiments/phase6_end_to_end.py', 'w') as f:
    f.write(content)

print("✅ Tokenizer fix applied!")
