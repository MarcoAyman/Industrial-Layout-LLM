import os
from datasets import load_from_disk, Dataset
import pytest

# Define the path where your pipeline saves data
HF_DATA_PATH = "/home/marco-hanna/Downloads/Master Degree/layout-llm-industrial/data/HF_data_loader" 

def test_dataset_exists():
    """Check if the pipeline actually created the output folder."""
    assert os.path.isdir(HF_DATA_PATH), f"Dataset directory {HF_DATA_PATH} not found!"

def test_dataset_loadable():
    """Verify Hugging Face can read the saved Arrow files."""
    try:
        ds = load_from_disk(HF_DATA_PATH)
        assert isinstance(ds, Dataset)
        assert len(ds) > 0
    except Exception as e:
        pytest.fail(f"Failed to load dataset from disk: {e}")

def test_expected_columns():
    """Ensure all required columns for training are present."""
    ds = load_from_disk(HF_DATA_PATH)
    expected_keys = {"instruction", "input", "output"} # Adjust based on your pipeline
    actual_keys = set(ds.column_names)
    
    assert expected_keys.issubset(actual_keys), f"Missing columns! Found: {actual_keys}"

def test_data_integrity():
    """Check a random sample to ensure it's not empty or corrupted."""
    ds = load_from_disk(HF_DATA_PATH)
    sample = ds[0]
    
    assert len(sample["instruction"]) > 0
    assert isinstance(sample["output"], str)
