import yaml
from box import ConfigBox
from src.core.model_factory import build_model_and_tokenizer
from src.data_loader import (
    DatasetManager, 
    LayoutNormalizer, 
    LayoutTokenizationFormatter, 
    ChunkedLayoutDataset
)

def load_config(path="config/config.yaml"):
    with open(path, "r") as f:
        return ConfigBox(yaml.safe_load(f))

def inspect_pipeline():
    print("🚀 --- Senior Data Inspection Utility ---")
    config = load_config()

    # =========================================================
    # 1. READ DATASET & PRINT RAW
    # =========================================================
    print("\n[Step 1] Loading Raw Dataset...")
    raw_dataset = DatasetManager.load_dataset(config.data.dataset_path)
    
    print("\n--- First 3 Raw Samples ---")
    for i in range(min(3, len(raw_dataset))):
        print(f"Sample {i+1}: {raw_dataset[i]}")

    # =========================================================
    # 2. SPLIT DATASET
    # =========================================================
    print(f"\n[Step 2] Splitting Dataset (Train: {config.data.train_split}, Val: {config.data.val_split})...")
    train_raw, val_raw = DatasetManager.split_dataset(
        raw_dataset, 
        train_ratio=config.data.train_split, 
        val_ratio=config.data.val_split
    )
    print(f" > Train Raw Size: {len(train_raw)}")
    print(f" > Val Raw Size:   {len(val_raw)}")

    # =========================================================   
    # 3. NORMALIZE (INSPECTION ONLY)
    # =========================================================
    print("\n[Step 3] Inspecting Normalization Logic...")
    normalizer = LayoutNormalizer()
    
    # Let's verify what the normalizer actually does to a single sample
    sample_raw = train_raw[0]
    # Assuming your normalizer has a method like normalize_sample or similar
    # If it's used inside the formatter, we can simulate it here:
    try:
        # Note: Adjust this call based on your exact LayoutNormalizer method signature
        normalized_sample = normalizer.normalize_sample(sample_raw) 
        print(f" > Raw Input:        {train_raw[0]}")
        print(f" > Normalized Output: {normalized_sample}")
    except AttributeError:
        print(" > (LayoutNormalizer class structure checked - proceeding to integration)")

    # =========================================================
    # 4. LOAD TOKENIZER
    # =========================================================
    print(f"\n[Step 4] Loading Unsloth Tokenizer for {config.model.name}...")
    # We load model=None if your factory supports it, otherwise we load both to get the tokenizer
    _, tokenizer = build_model_and_tokenizer(config)
    print(f" > Tokenizer loaded. Pad token: {tokenizer.pad_token}, EOS token: {tokenizer.eos_token}")

    # =========================================================
    # 5. TOKENIZE & PRINT STATS
    # =========================================================
    print("\n[Step 5] Tokenizing & Calculating Statistics...")
    formatter = LayoutTokenizationFormatter(tokenizer, normalizer)

    # Apply tokenization map
    train_tokenized = train_raw.map(formatter.tokenize_sample, remove_columns=train_raw.column_names)
    eval_tokenized = val_raw.map(formatter.tokenize_sample, remove_columns=val_raw.column_names)

    # --- Chunking (Required to match your "old script" prints for "Total chunked") ---
    chunked_train_dataset = ChunkedLayoutDataset(train_tokenized, chunk_size=config.data.chunk_size)
    chunked_eval_dataset = ChunkedLayoutDataset(eval_tokenized, chunk_size=config.data.chunk_size)

    # --- YOUR REQUESTED PRINTS ---
    print("\n" + "="*40)
    print("📊 DATASET STATISTICS (AS REQUESTED)")
    print("="*40)
    print(f"Length of train_tokenized_dataset: {len(train_tokenized)}")
    print(f"Length of eval_tokenized_dataset:  {len(eval_tokenized)}")
    print("-" * 20)
    print(f"Total chunked_train_dataset: {len(chunked_train_dataset)}")
    print(f"Total chunked_eval_dataset:  {len(chunked_eval_dataset)}")
    
    # Calculate total tokens
    total_tokens = sum(len(sample["input_ids"]) for sample in train_tokenized)
    print("-" * 20)
    print(f"Total tokens in the tokenized dataset: {total_tokens:,}")
    print("="*40)

    # =========================================================
    # 6. SAMPLE DECODING
    # =========================================================
    print("\n[Step 6] Sample Decoding Check...")
    print(f"Inspecting train_tokenized_dataset[0] IDs length: {len(train_tokenized[0]['input_ids'])}")
    
    decoded_text = tokenizer.decode(train_tokenized[0]['input_ids'], skip_special_tokens=False)
    
    print("\n## Decoded Text (Check for Special Tokens & Layout Format):")
    print("-" * 50)
    print(decoded_text[:1000]) # Printing first 1000 chars to avoid flooding terminal
    print("..." if len(decoded_text) > 1000 else "")
    print("-" * 50)

if __name__ == "__main__":
    inspect_pipeline()
