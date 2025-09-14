import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Provided data
data = [
    {"task": "emotion_default", "model": "bert-base-uncased", "base_avg": 0.565, "base_ci": 0.0, "meta_avg": 0.605, "meta_ci": 0.0, "p_val": 0.0},
    {"task": "imdb_default", "model": "bert-base-uncased", "base_avg": 0.85, "base_ci": 0.0, "meta_avg": 0.865, "meta_ci": 3.38e-16, "p_val": 0.0},
    {"task": "ag_news_default", "model": "bert-base-uncased", "base_avg": 0.85, "base_ci": 0.0, "meta_avg": 0.84, "meta_ci": 0.0, "p_val": 0.0},
    {"task": "yelp_polarity_default", "model": "bert-base-uncased", "base_avg": 0.91, "base_ci": 0.0, "meta_avg": 0.915, "meta_ci": 0.0, "p_val": 0.0},
    {"task": "emotion_default", "model": "roberta-base", "base_avg": 0.71, "base_ci": 0.0, "meta_avg": 0.78, "meta_ci": 3.38e-16, "p_val": 0.0},
    {"task": "imdb_default", "model": "roberta-base", "base_avg": 0.865, "base_ci": 3.38e-16, "meta_avg": 0.885, "meta_ci": 3.38e-16, "p_val": 0.0},
    {"task": "ag_news_default", "model": "roberta-base", "base_avg": 0.855, "base_ci": 0.0, "meta_avg": 0.87, "meta_ci": 0.0, "p_val": 0.0},
    {"task": "yelp_polarity_default", "model": "roberta-base", "base_avg": 0.94, "base_ci": 0.0, "meta_avg": 0.955, "meta_ci": 0.0, "p_val": 0.0}
]

df = pd.DataFrame(data)

# Create labels combining task and model
labels = [f"{row['task'].replace('_default','')}\n({row['model'].split('-')[0]})"
          for _, row in df.iterrows()]

x = np.arange(len(labels))
width = 0.35

fig, ax = plt.subplots(figsize=(12, 6))

# Plot base and meta bars (no error bars)
ax.bar(x - width/2, df["base_avg"], width, label="Random", color='#1f77b4')
ax.bar(x + width/2, df["meta_avg"], width, label="MetaLoRA", color='orange')

# No significance markers or black lines

ax.set_ylabel("Accuracy")
ax.set_title("Statistical Validation: Random vs. MetaLoRA on 8 Tasks")
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=45, ha='right')
ax.legend()
ax.set_ylim(0, 1.05)

plt.tight_layout()
plt.savefig("statistical_validation_clean.png", dpi=300)
plt.show()
