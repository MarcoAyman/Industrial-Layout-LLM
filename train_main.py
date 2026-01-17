import os
import yaml
import torch
from torch.utils.data import DataLoader
from box import ConfigBox  # Recommended: pip install python-box

# Import our professional modules
from src.core.model_factory import build_model_and_tokenizer
from src.data_loader import (
    DatasetManager, 
    LayoutNormalizer, 
    LayoutTokenizationFormatter, 
    ChunkedLayoutDataset
)
from src.training.trainer import LayoutTrainer

def load_config(path="config/config.yaml"):
    """Loads YAML configuration into a dot-accessible object."""
    with open(path, "r") as f:
        config_dict = yaml.safe_load(f)
    return ConfigBox(config_dict)

def main():
    # 1. Initialization
    print("--- Phase 1: Configuration & Environment Setup ---")
    config = load_config()
    device = config.training.device
    
    # 2. Model & Tokenizer Factory (Unsloth Powered)
    print(f"--- Phase 2: Loading Model {config.model.name} ---")
    model, tokenizer = build_model_and_tokenizer(config)

    # 3. Data Orchestration
    print("--- Phase 3: Data Loading and Splitting ---")
    raw_dataset = DatasetManager.load_dataset(config.data.dataset_path)
    train_raw, val_raw = DatasetManager.split_dataset(
        raw_dataset, 
        train_ratio=config.data.train_split, 
        val_ratio=config.data.val_split
    )

    # 4. Processing & Tokenization (Maintaining your exact logic)
    print("--- Phase 4: Normalizing and Tokenizing ---")
    normalizer = LayoutNormalizer()
    formatter = LayoutTokenizationFormatter(tokenizer, normalizer)

    # Apply the logic sequence (Normalize -> Tokenize -> Format)
    train_tokenized = train_raw.map(
        formatter.tokenize_sample, 
        remove_columns=train_raw.column_names
    )
    val_tokenized = val_raw.map(
        formatter.tokenize_sample, 
        remove_columns=val_raw.column_names
    )

    # 5. Chunking for Memory Efficiency
    print(f"--- Phase 5: Chunking into size {config.data.chunk_size} ---")
    train_chunked = ChunkedLayoutDataset(train_tokenized, chunk_size=config.data.chunk_size)
    val_chunked = ChunkedLayoutDataset(val_tokenized, chunk_size=config.data.chunk_size)

    # 6. DataLoaders
    train_loader = DataLoader(
        train_chunked, 
        batch_size=config.training.per_device_train_batch_size, 
        shuffle=True,
        pin_memory=True if device == "cuda" else False
    )
    eval_loader = DataLoader(
        val_chunked, 
        batch_size=config.training.val_batch_size, 
        shuffle=False,
        pin_memory=True if device == "cuda" else False
    )

    # 7. Training Execution
    print("--- Phase 6: Starting Training Engine ---")
    trainer = LayoutTrainer(model, tokenizer, config)
    
    # Run the training loop you provided (refactored into the trainer class)
    training_results = trainer.train(train_loader, eval_loader)

    # 8. Saving Final Model
    print("--- Phase 7: Saving and Merging Weights ---")
    trainer.save_model(config.training.output_dir)
    
    print("\n✅ Project LayoutLLM training pipeline completed successfully.")

if __name__ == "__main__":
    main()
