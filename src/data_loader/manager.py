import logging
from datasets import load_from_disk

logger = logging.getLogger(__name__)

class DatasetManager:
    """Orchestrates the loading and splitting of the layout dataset."""
    
    @staticmethod
    def load_dataset(dataset_path: str):
        """Loads the dataset from the specified disk path."""
        logger.info(f"Loading dataset from {dataset_path}...")
        dataset = load_from_disk(dataset_path)
        logger.info(f"Dataset loaded successfully. Total samples: {len(dataset)}")
        return dataset

    @staticmethod
    def split_dataset(dataset, train_ratio=0.99, val_ratio=0.01):
        """Shuffles and splits the dataset into training and validation sets."""
        # Setting a seed ensures reproducibility
        shuffled_dataset = dataset.shuffle(seed=42)  

        # Calculate split sizes
        total_samples = len(shuffled_dataset)
        train_size = int(train_ratio * total_samples)
        val_size = int(val_ratio * total_samples)

        logger.info(f"Dataset split: {train_size} training samples, {val_size} validation samples.")

        # Split the dataset
        train_dataset = shuffled_dataset.select(range(train_size))
        val_dataset = shuffled_dataset.select(range(train_size, train_size + val_size)) 

        return train_dataset, val_dataset
