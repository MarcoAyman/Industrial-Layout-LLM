import os
import shutil
import subprocess
import logging
import json
import traceback
from pathlib import Path
from datasets import Dataset
from tqdm import tqdm

# --- Configuration ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("pipeline.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class DataPipeline:
    def __init__(self, root_dir: str):
        self.root_dir = Path(root_dir)
        self.aggregated_dir = self.root_dir / "Full_Augmented_dataset"
        self.hf_output_dir = self.root_dir / "HF_data_loader"
        
        # Output folders to exclude from processing
        self.excluded_dirs = {
            self.aggregated_dir.name, 
            self.hf_output_dir.name, 
            "__pycache__", 
            ".git",
            ".ipynb_checkpoints"
        }

    def run_augmentation_scripts(self):
        """
        Iterates through subdirectories, executes the augmentation scripts.
        """
        logger.info("--- PHASE 1: Executing Augmentation Scripts ---")
        
        subdirs = [
            d for d in self.root_dir.iterdir() 
            if d.is_dir() and d.name not in self.excluded_dirs
        ]

        if not subdirs:
            logger.warning(f"No subdirectories found in {self.root_dir}")
            return

        for subdir in tqdm(subdirs, desc="Processing Layout Folders"):
            # Look for python scripts (excluding common generic names if necessary)
            scripts = list(subdir.glob("*.py"))
            
            if not scripts:
                continue
                
            # Pick the first script found
            script_path = scripts[0]
            logger.info(f"Running: {script_path.name} in {subdir.name}")
            
            try:
                subprocess.run(
                    ["python", script_path.name], 
                    cwd=subdir, 
                    check=True,
                    capture_output=True # Change to False if you want to see script print outputs
                )
            except subprocess.CalledProcessError as e:
                # We log the stderr to see why the script failed
                logger.error(f"Error running {script_path.name}. Log: {e.stderr.decode('utf-8')}")

    def aggregate_data(self):
        """
        Collects all JSON files into one folder.
        """
        logger.info("--- PHASE 2: Aggregating Data ---")
        
        if self.aggregated_dir.exists():
            shutil.rmtree(self.aggregated_dir)
        self.aggregated_dir.mkdir(parents=True)

        count = 0
        subdirs = [
            d for d in self.root_dir.iterdir() 
            if d.is_dir() and d.name not in self.excluded_dirs
        ]

        for subdir in tqdm(subdirs, desc="Aggregating Files"):
            json_files = list(subdir.glob("*.json"))
            
            for file_path in json_files:
                # Optional: Skip base_layout if you only want augmented versions
                # if "base_layout" in file_path.name: continue

                new_filename = f"{subdir.name}_{file_path.name}"
                dest_path = self.aggregated_dir / new_filename
                
                shutil.copy2(file_path, dest_path)
                count += 1
                
        logger.info(f"Aggregated {count} files.")

    def create_hf_dataloader(self):
        """
        Robustly reads JSON files and converts them to HF Dataset.
        """
        logger.info("--- PHASE 3: Creating Hugging Face Dataset ---")
        
        json_files = list(self.aggregated_dir.glob("*.json"))
        
        if not json_files:
            logger.error("No JSON files found to process.")
            return

        data_list = []
        valid_files = 0
        failed_files = 0

        logger.info(f"Reading {len(json_files)} files...")
        
        for file_path in tqdm(json_files, desc="Reading JSONs"):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = json.load(f)
                    
                    # Ensure content is a dictionary (single sample) 
                    # If your files contain a LIST of samples, use data_list.extend(content)
                    if isinstance(content, dict):
                        data_list.append(content)
                    elif isinstance(content, list):
                        data_list.extend(content)
                    else:
                        logger.warning(f"Skipping {file_path.name}: Root content is not dict or list.")
                        failed_files += 1
                        continue

                    valid_files += 1
            except json.JSONDecodeError as e:
                logger.error(f"JSON Error in {file_path.name}: {e}")
                failed_files += 1
            except Exception as e:
                logger.error(f"Read Error in {file_path.name}: {e}")
                failed_files += 1

        if not data_list:
            logger.error("No valid data loaded. Cannot create dataset.")
            return

        logger.info(f"Constructing Dataset from {len(data_list)} valid samples...")
        
        try:
            # Create dataset directly from the list of dictionaries
            dataset = Dataset.from_list(data_list)
            
            logger.info(f"Dataset Info: {dataset}")
            
            # Save to disk
            dataset.save_to_disk(str(self.hf_output_dir))
            logger.info(f"✅ Success! Dataset saved to {self.hf_output_dir}")
            
        except Exception as e:
            logger.error("Failed during Dataset.from_list or save_to_disk.")
            logger.error(traceback.format_exc())

    def run(self):
        self.run_augmentation_scripts()
        self.aggregate_data()
        self.create_hf_dataloader()

if __name__ == "__main__":
    pipeline = DataPipeline(root_dir=os.getcwd())
    pipeline.run()
