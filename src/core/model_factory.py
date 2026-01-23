import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig
)
from peft import (
    prepare_model_for_kbit_training,
    LoraConfig,
    get_peft_model
)

def build_model_and_tokenizer(config):
    """
    Builds the model and tokenizer using standard Hugging Face & PEFT libraries.
    Includes detailed prints for freezing verification and parameter counting.
    """
    print(f"Device selected: {config.training.device}")

    # 1. Configure Quantization
    bnb_config = None
    if config.model.load_in_4bit and config.training.device == "cuda":
        print("Loading model with 4-bit quantization (NF4)...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        print("Loading model without quantization...")

    # 2. Load Base Model
    model = AutoModelForCausalLM.from_pretrained(
        config.model.name,
        quantization_config=bnb_config,
        device_map={"": config.training.device},
        trust_remote_code=True
    )

    # --- YOUR REQUESTED PRINTS: BEFORE FREEZING ---
    # Calculate all parameters (requires_grad is True by default on load)
    total_params_before = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n - - -> Total trainable parameters BEFORE freezing: {total_params_before / 1e6:.2f} Million\n")

    # --- MANUAL FREEZING LOGIC ---
    # We freeze all parameters first. PEFT will later unfreeze just the LoRA ones.
    for param in model.parameters():
        param.requires_grad = False
    
    print("Base model layers are frozen.")

    # 3. Load Tokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        config.model.name,
        trust_remote_code=True
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right" # Important for training logic

    # 4. Resize Embeddings Check
    # If tokenizer has more tokens than model (e.g. special tokens), resize model
    if len(tokenizer) > model.get_input_embeddings().weight.shape[0]:
        print(" #####  WARNING: Resizing the embedding matrix to match the tokenizer vocab size.")
        model.resize_token_embeddings(len(tokenizer))
    
    model.config.use_cache = config.training.use_cache
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # 5. Prepare for k-bit training (Stabilizes norms for 4-bit/8-bit)
    model = prepare_model_for_kbit_training(model)

    # 6. Configure LoRA
    print("Applying LoRA config...")
    peft_config = LoraConfig(
        r=config.lora.r,
        lora_alpha=config.lora.lora_alpha,
        # Using the standard Llama-3 target modules you requested
        target_modules=config.lora.target_modules, 
        lora_dropout=config.lora.lora_dropout,
        bias=config.lora.bias,
        task_type="CAUSAL_LM"
    )
    
    # This automatically unfreezes the specific LoRA layers
    model = get_peft_model(model, peft_config)
    
    # 7. Final Verification
    print("\n - - -> Final Model Stats:")
    model.print_trainable_parameters()
    print("Model and tokenizer loaded successfully.")
    
    return model, tokenizer
