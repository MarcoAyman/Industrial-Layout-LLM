import random
from copy import deepcopy

class LayoutTokenizationFormatter:
    def __init__(self, tokenizer, normalizer):
        self.tokenizer = tokenizer
        self.normalizer = normalizer

    def tokenize_sample(self, sample):
        # 1. Normalize (using the processor class)
        normalized_sample = self.normalizer.normalize_sample(sample)
        # Note: Your logic reassigned normalized_sample = sample immediately after
        normalized_sample = sample 

        # 2. Save the normalized sample as the response (label)
        response_json_str = str(normalized_sample).replace("'", '"')

        # 3. Create a manipulated copy for the instruction (prompt_d)
        prompt_d = deepcopy(normalized_sample)  # Using deepcopy for safety
        manipulated_objects = []
        
        for obj in prompt_d["objects"]:
            if "object_coordinate" in obj:
                del obj["object_coordinate"]

            # Randomly drop other keys
            keys_to_keep = list(obj.keys())
            for key in keys_to_keep:
                if random.random() < 0.5:  
                    del obj[key]

            # Add non-empty objects to the new list
            if obj: 
                manipulated_objects.append(obj)
        
        # Update objects list and handle empty case
        prompt_d["objects"] = manipulated_objects
        if len(prompt_d["objects"]) == 0:
            del prompt_d["objects"]
            
        prompt_d_json_str = str(prompt_d).replace("'",'"')

        # 4. Construct the prompt strings
        user_str = f" specifications:{prompt_d_json_str}"
        instruction_str = (
            'you are to design and generate a 2D industrial work area layout in JSON structure. the work area consists of two objects workbenches and shelves.'
            'Each object is defined by a list of "object_coordinates" not polygon vertices. Ensure objects do not overlap and follow '
            'the arrangement constraints: workbenches must follow a U-shaped arrangement to support workflow efficiency,'
            'with adjustable spacing, shelves must follow a linear arrangement either horizontal or vertical aligned on the boundary.'
            'You have to also match the specifications passed by the user in a JSON structure when they exist.'
        )

        prompt_str = (
            f"<|start_header_id|>system<|end_header_id|> {instruction_str}<|eot_id|>"
            f"<|start_header_id|>user<|end_header_id|> {user_str}<|eot_id|>"
            f"<|start_header_id|>assistant<|end_header_id|>"
        )

        # 5. Tokenize Prompt and Response
        prompt = self.tokenizer(f"{self.tokenizer.bos_token}{prompt_str}", add_special_tokens=False)
        response = self.tokenizer(f"{response_json_str}{self.tokenizer.eos_token}", add_special_tokens=False)

        # 6. Combine and Label (Masking prompt with -100)
        input_ids = prompt['input_ids'] + response['input_ids']
        attention_mask = [1] * len(input_ids)
        labels = [-100] * len(prompt['input_ids']) + response['input_ids']

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels
        }
