import matplotlib.pyplot as plt
import numpy as np

# Training times from JSON
training_times = {
    "cola": {"MetaLoRA": 95.5867, "fixed_low": 79.4034, "fixed_high": 91.2192},
    "mrpc": {"MetaLoRA": 90.1439, "fixed_low": 87.2358, "fixed_high": 97.8507},
    "stsb": {"MetaLoRA": 86.0438, "fixed_low": 74.4843, "fixed_high": 99.9898},
    "qqp": {"MetaLoRA": 85.8767, "fixed_low": 78.8736, "fixed_high": 100.9904},
}

tasks = list(training_times.keys())
x = np.arange(len(tasks))

# Compute overhead reduction (time saved = best fixed - MetaLoRA)
time_saved = []
for task, times in training_times.items():
    best_fixed = min(times["fixed_low"], times["fixed_high"])
    saved = best_fixed - times["MetaLoRA"]
    time_saved.append(saved)

# Plot
fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(tasks, time_saved, color="skyblue")

ax.set_ylabel("Time Saved (seconds)")
ax.set_title("Search Overhead Reduction (MetaLoRA vs. Fixed)")

# Annotate bars
for bar in bars:
    height = bar.get_height()
    ax.annotate(f"{height:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center", va="bottom")

plt.tight_layout()
plt.savefig("search_overhead_redbdbdbdbdbuction.png", dpi=300)
plt.show()
