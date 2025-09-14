import sys
import json
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import analyzer directly
from phase2_sensitivity import Phase2SensitivityAnalyzer

# Load completed configs
results_file = 'results/phase2_sensitivity_20250906_114818.json'
with open(results_file) as f:
    completed = json.load(f)

# Initialize analyzer
analyzer = Phase2SensitivityAnalyzer(
    model_name="gpt2-medium",
    batch_size=8,
    learning_rate=5e-5,
    num_epochs=2,
    max_length=256
)

# Only run missing rank 16 configs
analyzer.ranks = [16]

# Inject completed results and experiment name
analyzer.results = completed
analyzer.experiment_name = os.path.splitext(os.path.basename(results_file))[0]

# Run only the missing configs and analyze
analyzer.run_sensitivity_analysis()
analyzer.analyze_results()
