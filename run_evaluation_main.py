from src.evaluation.evaluator import Evaluator
import yaml
from box import ConfigBox
import os

if __name__ == "__main__":
    # Load config safely
    config_path = "config/config.yaml"
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            config = ConfigBox(yaml.safe_load(f))
        results_dir = config.inference.inference_results
    else:
        # Fallback if running standalone
        results_dir = "inference_results"

    print(f"Running evaluation on directory: {results_dir}")
    
    evaluator = Evaluator(results_dir)
    evaluator.run()
