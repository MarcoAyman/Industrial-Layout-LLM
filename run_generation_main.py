import yaml
from box import ConfigBox
from datasets import load_from_disk
from src.core.model_loader import ModelLoader
from src.inference.prompt_factory import PromptFactory
from src.inference.engine import InferenceEngine
from src.data_loader.processor import LayoutNormalizer

def main():
    # Load Config
    with open("config/config.yaml", "r") as f:
        config = ConfigBox(yaml.safe_load(f))

    # Initialize Components
    model, tokenizer = ModelLoader.load_inference_model(config)
    normalizer = LayoutNormalizer()
    prompt_gen = PromptFactory(config)
    engine = InferenceEngine(model, tokenizer, config)

    # Load Inference Dataset
    dataset = load_from_disk(config.data.inf_data)
    print(f"Loaded {len(dataset)} samples for inference.")

    # Run Inference
    engine.run_benchmark(dataset, prompt_gen, normalizer)
    print(f"✅ Inference complete. Results saved to {config.inference.inference_results}")

if __name__ == "__main__":
    main()
