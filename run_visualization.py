import os
import json
import glob
from src.visualization.visualizer import LayoutVisualizer
import yaml
from box import ConfigBox

def main():
    # 1. Load Config to find paths
    try:
        with open("config/config.yaml", "r") as f:
            config = ConfigBox(yaml.safe_load(f))
            results_dir = config.inference.inference_results
    except:
        results_dir = "inference_results" # Fallback

    # 2. Setup Output Directory
    vis_output_dir = os.path.join(results_dir, "visualizations")
    visualizer = LayoutVisualizer(vis_output_dir)
    
    # 3. Load Files
    json_files = glob.glob(os.path.join(results_dir, "*.json"))
    print(f"Found {len(json_files)} result files. Generating plots...")

    for filepath in json_files:
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            filename = os.path.basename(filepath)
            
            # Extract Data
            ground_truth = data.get("ground_truth", {})
            # Handle the specific structure where outputs are in 'json_output' dict
            generated = data.get("json_output", {})
            
            # Safety check: if 'json_output' is a list (older format), wrap it
            if isinstance(generated, list):
                generated = {f"sample_{i+1}": g for i, g in enumerate(generated)}
            
            # Generate Plot
            visualizer.compare_layouts(filename, ground_truth, generated)
            
        except Exception as e:
            print(f"Skipping {filepath} due to error: {e}")

if __name__ == "__main__":
    main()
