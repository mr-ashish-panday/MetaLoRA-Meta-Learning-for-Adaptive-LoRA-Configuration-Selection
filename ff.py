import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Hardcoded SST-2 sensitivity data from Table I
ranks = [1, 2, 4, 8, 16, 32]
data = {
    'attention_only': [0.92778, 0.92778, 0.91997, 0.92889, 0.92889, 0.92666],
    'ffn_only':       [0.93005, 0.93578, 0.92431, 0.93349, 0.93693, 0.93335],
    'both':           [0.93693, 0.93693, 0.94037, 0.93807, 0.93693, 0.93558]
}

# Create DataFrame and save CSV
df = pd.DataFrame(data, index=ranks)
df.index.name = 'rank'
df.to_csv('phase2_sensitivity.csv')

# Generate heatmap
plt.figure(figsize=(6, 4))
sns.heatmap(df, annot=True, fmt='.5f', cmap='Blues')

plt.title('Phase 2 Sensitivity Heatmap (SST-2 Accuracy)')
plt.xlabel('LoRA Modules')
plt.ylabel('Rank')
plt.tight_layout()
plt.savefig('fig1_sensitivity.png', dpi=300)
plt.close()
plt.tight_layout()
plt.savefig("heatmap.png", dpi=300)
plt.show()