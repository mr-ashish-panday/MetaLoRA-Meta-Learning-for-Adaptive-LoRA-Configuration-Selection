import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Input data
data = [
    {"task": "emotion_default",    "model": "bert-base-uncased", "improvement": 0.0400},
    {"task": "imdb_default",       "model": "bert-base-uncased", "improvement": 0.0150},
    {"task": "ag_news_default",    "model": "bert-base-uncased", "improvement": -0.0100},
    {"task": "yelp_polarity_default","model": "bert-base-uncased","improvement": 0.0050},
    {"task": "emotion_default",    "model": "roberta-base",      "improvement": 0.0700},
    {"task": "imdb_default",       "model": "roberta-base",      "improvement": 0.0200},
    {"task": "ag_news_default",    "model": "roberta-base",      "improvement": 0.0150},
    {"task": "yelp_polarity_default","model": "roberta-base",    "improvement": 0.0150},
]

# Convert to DataFrame
df = pd.DataFrame(data)

# Pivot table for heatmap (models × tasks)
heatmap_data = df.pivot(index="model", columns="task", values="improvement")

# Plot heatmap using the same “Blues” sequential palette
plt.figure(figsize=(10, 4))
sns.heatmap(
    heatmap_data,
    annot=True,
    fmt=".3f",
    cmap="Blues",
    linewidths=0.5,
    cbar_kws={'label': 'Improvement'}
)
plt.title("Phase 7 Improvement Heatmap (Improvement Magnitude across Model × Task)")
plt.ylabel("Model")
plt.xlabel("Task")
plt.xticks(rotation=30, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig("fig7_phase7_heatmap.png", dpi=300)
plt.close()
