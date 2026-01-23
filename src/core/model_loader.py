import torch
import os
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

class ModelLoader:
    @staticmethod
    def load_inference_model(config):
        """
        Loads the base model in 4-bit first, then attaches the 30MB adapters.
        """
        # 1. Base Model ID (e.g., meta-llama/Llama-3.2-1B-Instruct)
        base_model_id = config.model.name 
        # 2. Path to your 30MB adapter folder (e.g., "final_model")
        adapter_path = config.inference.model_path 
        
        print(f"📦 Loading Base Model: {base_model_id}")
        
        # Configure Quantization (identical to training to ensure compatibility)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

        # 1. Load Base Model in 4-bit
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            quantization_config=bnb_config,
            device_map={"": config.training.device}, # Force to CUDA
            trust_remote_code=True,
        )

        # 2. Load Tokenizer (load from adapter_path to get any saved special tokens)
        tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
        tokenizer.pad_token = tokenizer.eos_token

        # 3. Attach LoRA Adapters (This turns 30MB into a functioning brain)
        print(f"🧠 Attaching LoRA Adapters from: {adapter_path}")
        model = PeftModel.from_pretrained(
            base_model, 
            adapter_path,
            device_map={"": config.training.device}
        )

        # 4. Final Optimization
        model.config.use_cache = config.inference.use_cache
        model.eval() # Set to evaluation mode
        
        print("✅ Inference model ready.")
        return model, tokenizer
