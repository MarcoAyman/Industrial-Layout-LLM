import os
import json
import torch
import re
from tqdm import tqdm
from copy import deepcopy
from src.inference.json_repair import repair_json

class InferenceEngine:
    def __init__(self, model, tokenizer, config):
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = config.inference

    def extract_json(self, text):
        """Professional JSON extraction that targets the Assistant's specific output."""
        try:
            # Targets content after 'assistant' specifically to avoid input specs
            match = re.search(r'assistant\s*(\{.*)', text, re.DOTALL)
            
            if match:
                json_str = match.group(1).strip()
            else:
                # Fallback to the last JSON block found in the string
                last_bracket = text.rfind('{')
                if last_bracket == -1: return {}
                json_str = text[last_bracket:].strip()

            json_str = json_str.replace('```json', '').replace('```', '').strip()

            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                # Use your repair logic if standard parsing fails
                return repair_json(json_str, return_objects=True) or {}
        except Exception:
            return {}

    def run_benchmark(self, dataset, prompt_factory, normalizer):
        """Iterates through the dataset and handles multiple generated samples."""
        os.makedirs(self.cfg.inference_results, exist_ok=True)
        num_samples = self.cfg.benchmarking.num_samples

        for idx, sample in enumerate(tqdm(dataset, desc="Generating Layouts")):
            normalized_sample = normalizer.normalize_sample(deepcopy(sample))
            user_spec = prompt_factory.create_user_prompt(normalized_sample)
            full_prompt = prompt_factory.build_full_llama_prompt(user_spec)

            inputs = self.tokenizer(full_prompt, return_tensors="pt").to("cuda")

            with torch.no_grad():
                output_tokens = self.model.generate(
                    **inputs,
                    max_new_tokens=self.cfg.generation.max_new_tokens,
                    temperature=self.cfg.generation.temperature,
                    do_sample=self.cfg.generation.do_sample,
                    repetition_penalty=self.cfg.generation.repetition_penalty,
                    num_return_sequences=num_samples  # Correctly generate N samples
                )
            
            # Initialize the output structure
            output_data = {
                "input_prompt": user_spec if self.cfg.prompt.data_to_save.input_prompt else None,
                "ground_truth": normalized_sample if self.cfg.prompt.data_to_save.ground_truth else None,
                "raw_text": [], # Store all raw outputs if needed
                "json_output": {} # This will store json_output1, json_output2, etc.
            }

            # Loop through all returned sequences
            for s_idx in range(num_samples):
                decoded = self.tokenizer.decode(output_tokens[s_idx], skip_special_tokens=True)
                predicted_json = self.extract_json(decoded)
                
                # Dynamic naming: json_output1, json_output2...
                key_name = f"json_output{s_idx + 1}"
                output_data["json_output"][key_name] = predicted_json
                
                if self.cfg.benchmarking.save_raw_output:
                    output_data["raw_text"].append(decoded)

            # Save the multi-sample result
            save_path = os.path.join(self.cfg.inference_results, f"sample_{idx:03d}.json")
            with open(save_path, "w") as f:
                json.dump(output_data, f, indent=4)