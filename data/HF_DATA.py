from datasets import Dataset
from pathlib import Path
import json
import random

def create_hf_dataset(input_dir, output_dir):
    input_path = Path(input_dir)
    if not input_path.exists():
        raise FileNotFoundError(f"Input directory '{input_dir}' does not exist.")

    # Read and load JSON files
    data = []
    for file in input_path.glob("*.json"):
        with open(file, "r") as f:
            data.append(json.load(f))

    # Shuffle the data
    # random.shuffle(data)

    # Create a Hugging Face Dataset and save it
    dataset = Dataset.from_list(data)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(output_path))
    print(f"Dataset saved to: {output_path}")

    # Optionally: load and verify the dataset
    loaded_dataset = Dataset.load_from_disk(str(output_path))
    print(f"Sample record:\n{loaded_dataset[0]}")

# Example usage
input_directory = "/home/marco-hanna/Downloads/Master Degree/layout-llm-industrial/data/Full_Augmented_dataset"
output_directory = "/home/marco-hanna/Downloads/Master Degree/layout-llm-industrial/data/datahf"
create_hf_dataset(input_directory, output_directory)


