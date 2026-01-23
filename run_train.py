import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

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
from clear_gpu import professional_vram_cleanup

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
    
    # 2. Model & Tokenizer Factory
    print(f"--- Phase 2: Loading Model {config.model.name} ---")
    model, tokenizer = build_model_and_tokenizer(config)

    # 3. Data Orchestration
    print("--- Phase 3: Data Loading and Splitting ---")
    raw_dataset = DatasetManager.load_dataset(config.data.train_data)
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

    # ================= INSPECTION BLOCK =================
    print("\n🔍 --- DEBUG INSPECTION: Checking Tokenized Data ---")
    
    # check the first sample
    sample_data = train_tokenized[0] 
    
    print(f"Full Sequence Length: {len(sample_data['input_ids'])}")
    
    # 1. Decode the Full Input (What the model sees as context + target)
    decoded_input = tokenizer.decode(sample_data['input_ids'], skip_special_tokens=False)
    print(f"\n[FULL DECODED INPUT]:\n{decoded_input}")
    
    # 2. Decode the Labels (The specific tokens the model computes loss on)
    # We must filter out -100 because tokenizer cannot decode -100
    valid_labels = [l for l in sample_data['labels'] if l != -100]
    decoded_labels = tokenizer.decode(valid_labels, skip_special_tokens=False)
    
    print(f"\n[DECODED LABELS (Target Generation)]:\n{decoded_labels}")
    
    print("-------------------------------------------\n")
    # ====================================================
    # 4. Processing & Tokenization
    # ... your existing map calls ...

    # --- DEBUG INSPECTION START ---
    print("\n🔍 INSPECTING PROCESSED DATA...")
    # Get the first sample from the tokenized training set
    inspect_sample = train_tokenized[0]
    
    # Decode input_ids (the sequence provided to the model)
    full_text = tokenizer.decode(inspect_sample['input_ids'])
    print(f"\n[FULL SEQUENCE]:\n{full_text}")

    # Decode labels (ignoring the -100 masking value)
    label_ids = [l for l in inspect_sample['labels'] if l != -100]
    decoded_labels = tokenizer.decode(label_ids)
    print(f"\n[TARGET LABELS (What model learns to generate)]:\n{decoded_labels}")
    # --- DEBUG INSPECTION END ---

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

    # --- ADD CLEANUP HERE ---
    print("🧹 Cleaning up GPU for inference...")
    del trainer
    del model
    # Note: Keep the tokenizer if you need it for inference
    professional_vram_cleanup() 
    # ------------------------

if __name__ == "__main__":
    main()
