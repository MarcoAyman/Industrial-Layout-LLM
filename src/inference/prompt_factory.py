import random
from copy import deepcopy

class PromptFactory:
    def __init__(self, config):
        self.system_instruction = config.inference.prompt.system_instruction

    def create_user_prompt(self, raw_sample):
        """
        Mimics the training-time 'manipulation' to create a specification-only prompt.
        Drops coordinates but keeps constraints.
        """
        prompt_d = deepcopy(raw_sample)
        if "objects" in prompt_d:
            manipulated_objects = []
            for obj in prompt_d["objects"]:
                if "object_coordinate" in obj:
                    del obj["object_coordinate"]
                # Randomly keep some keys to simulate partial specs
                keys_to_keep = [k for k in obj.keys() if random.random() < 0.5]
                filtered_obj = {k: obj[k] for k in keys_to_keep}
                if filtered_obj:
                    manipulated_objects.append(filtered_obj)
            prompt_d["objects"] = manipulated_objects
            if not prompt_d["objects"]:
                del prompt_d["objects"]

        return f"specifications: {prompt_d}".replace("'", '"')

    def build_full_llama_prompt(self, user_str):
        """Constructs the Llama-3 instruction format."""
        return (
            f"<|start_header_id|>system<|end_header_id|> {self.system_instruction}<|eot_id|>"
            f"<|start_header_id|>user<|end_header_id|> {user_str}<|eot_id|>"
            f"<|start_header_id|>assistant<|end_header_id|> "
        )
