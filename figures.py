import matplotlib.pyplot as plt
import numpy as np

# Extracted results from the provided JSON
results = [
    {
        "task_name": "glue/cola",
        "predicted_performance": {"eval_accuracy": 0.695},
        "baseline_performances": {
            "fixed_low": {"eval_accuracy": 0.695},
            "fixed_high": {"eval_accuracy": 0.695},
        },
    },
    {
        "task_name": "glue/mrpc",
        "predicted_performance": {"eval_accuracy": 0.725},
        "baseline_performances": {
            "fixed_low": {"eval_accuracy": 0.69},
            "fixed_high": {"eval_accuracy": 0.725},
        },
    },
    {
        "task_name": "glue/stsb",
        "predicted_performance": {"eval_pearson": 0.5135},
        "baseline_performances": {
            "fixed_low": {"eval_pearson": 0.5987},
            "fixed_high": {"eval_pearson": 0.5135},
        },
    },
    {
        "task_name": "glue/qqp",
        "predicted_performance": {"eval_accuracy": 0.74},
        "baseline_performances": {
            "fixed_low": {"eval_accuracy": 0.69},
            "fixed_high": {"eval_accuracy": 0.74},
        },
    },
]

# Prepare data for plotting
tasks = [r["task_name"].split("/")[-1].upper() for r in results]
x = np.arange(len(tasks))

metaloRA_scores = []
fixed_scores = []

for r in results:
    if "eval_accuracy" in r["predicted_performance"]:
        metaloRA_scores.append(r["predicted_performance"]["eval_accuracy"])
        fixed_scores.append(
            max(
                r["baseline_performances"]["fixed_low"]["eval_accuracy"],
                r["baseline_performances"]["fixed_high"]["eval_accuracy"],
            )
        )
    else:  # STSB uses pearson correlation
        metaloRA_scores.append(r["predicted_performance"]["eval_pearson"])
        fixed_scores.append(
            max(
                r["baseline_performances"]["fixed_low"]["eval_pearson"],
                r["baseline_performances"]["fixed_high"]["eval_pearson"],
            )
        )

# Plot
width = 0.35
fig, ax = plt.subplots(figsize=(10, 6))
rects1 = ax.bar(x - width/2, metaloRA_scores, width, label="MetaLoRA")
rects2 = ax.bar(x + width/2, fixed_scores, width, label="Fixed")

ax.set_ylabel("Score (Accuracy / Pearson)")
ax.set_title("MetaLoRA vs. Fixed on GLUE Tasks")
ax.set_xticks(x)
ax.set_xticklabels(tasks)
ax.legend()

# Annotate bars
def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f"{height:.2f}",
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center", va="bottom")

autolabel(rects1)
autolabel(rects2)

plt.tight_layout()

# Save in the same folder as your script
plt.savefig("metaloRA_vs_fixed_glue.png", dpi=300)

# OR save in a specific folder
plt.savefig("figures/metaloRA_vs_fixed_glue.png", dpi=300)


plt.show()

output_path
