import os
import sys
import glob
import json
import yaml
import random
import subprocess
import shutil
from pathlib import Path
from box import ConfigBox
from datasets import Dataset

# Define Project Root for portability (Works on any machine/OS)
PROJECT_ROOT = Path(__file__).parent.resolve()

def load_config():
    config_path = PROJECT_ROOT / "config" / "config.yaml"
    with open(config_path, "r") as f:
        return ConfigBox(yaml.safe_load(f))

def step_1_generate_layouts(config):
    """
    Locates subfolders in 'raw_data', finds python scripts, and executes them
    to generate the raw JSON layouts.
    """
    raw_data_dir = PROJECT_ROOT / config.data.raw_data
    
    if not raw_data_dir.exists():
        raise FileNotFoundError(f"❌ Critical Error: Raw data directory not found at {raw_data_dir}")

    print(f"\n🚀 [Step 1] Starting Data Generation in: {raw_data_dir}")
    
    # Find all subdirectories
    subfolders = [f for f in raw_data_dir.iterdir() if f.is_dir()]
    
    for folder in subfolders:
        # Find the python script inside the folder (assuming 1 script per folder)
        scripts = list(folder.glob("*.py"))
        
        if not scripts:
            print(f"   ⚠️  No script found in {folder.name}, skipping.")
            continue
            
        script_path = scripts[0]
        print(f"   running generator: {script_path.name}...")
        
        try:
            # Run the script using the SAME python interpreter as this pipeline
            # cwd=folder ensures files are saved inside that subfolder
            subprocess.check_call(
                [sys.executable, str(script_path)], 
                cwd=folder,
                stdout=subprocess.DEVNULL, # Suppress stdout to keep terminal clean
                stderr=subprocess.STDOUT
            )
        except subprocess.CalledProcessError as e:
            print(f"   ❌ Failed to run {script_path.name}: {e}")

    print("✅ Generation Complete.")

def step_2_collect_and_split(config):
    """
    Reads all generated .json files, aggregates them, and splits into Train/Inference.
    """
    print(f"\n📦 [Step 2] Collecting and Splitting Data...")
    raw_data_dir = PROJECT_ROOT / config.data.raw_data
    
    # Recursively find all json files in the raw_data directory
    # We verify it's a file to avoid picking up directories
    all_json_files = [
        p for p in raw_data_dir.rglob("*.json") 
        if p.is_file() and "schema" not in p.name.lower() # Optional: ignore schema files if any
    ]
    
    if not all_json_files:
        raise RuntimeError("No JSON files found! Did Step 1 run correctly?")

    print(f"   Found {len(all_json_files)} total layout files.")

    # Load data into memory
    all_layouts = []
    for json_file in all_json_files:
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                content = json.load(f)
                # Ensure we handle both single objects and lists of objects
                if isinstance(content, list):
                    all_layouts.extend(content)
                else:
                    all_layouts.append(content)
        except json.JSONDecodeError:
            print(f"   ⚠️  Skipping corrupted file: {json_file.name}")

    # Professional Shuffle
    random.seed(42) # Fixed seed for reproducibility
    random.shuffle(all_layouts)

    # Split
    split_idx = int(len(all_layouts) * config.data.train_inf_split)
    train_set = all_layouts[:split_idx]
    inf_set = all_layouts[split_idx:]

    print(f"   Stats: {len(train_set)} Training samples | {len(inf_set)} Inference samples")
    return train_set, inf_set

def step_3_save_hf_datasets(train_list, inf_list, config):
    """
    Converts lists to HuggingFace Datasets and saves to disk.
    """
    print(f"\n💾 [Step 3] Saving HuggingFace Datasets...")
    
    # Resolve absolute paths
    train_path = PROJECT_ROOT / config.data.train_data
    inf_path = PROJECT_ROOT / config.data.inf_data

    # Create Datasets
    # Assumes your JSONs have keys like 'instruction', 'output', or raw layout keys
    # If raw keys, we just save them as is.
    if train_list:
        ds_train = Dataset.from_list(train_list)
        ds_train.save_to_disk(str(train_path))
        print(f"   ✅ Saved Train Data to: {train_path}")
    
    if inf_list:
        ds_inf = Dataset.from_list(inf_list)
        ds_inf.save_to_disk(str(inf_path))
        print(f"   ✅ Saved Inference Data to: {inf_path}")

def main():
    try:
        config = load_config()
        
        # 1. Execute sub-scripts to generate data
        step_1_generate_layouts(config)
        
        # 2. Aggregation & Splitting
        train_data, inf_data = step_2_collect_and_split(config)
        
        # 3. Create & Save HF Loaders
        step_3_save_hf_datasets(train_data, inf_data, config)
        
        print("\n✨ Pipeline Finished Successfully.")
        
    except Exception as e:
        print(f"\n❌ Pipeline Failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()