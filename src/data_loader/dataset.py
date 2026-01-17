import torch
from torch.utils.data import Dataset
from tqdm import tqdm

class ChunkedLayoutDataset(Dataset):
    def __init__(self, tokenized_dataset, chunk_size=1024):
        self.samples = []
        self.chunk_size = chunk_size
        
        buffer = {"input_ids": [], "attention_mask": [], "labels": []}

        for sample in tqdm(tokenized_dataset, desc="Chunking Dataset"):
            # Concatenate current sample to buffer
            for k in buffer:
                buffer[k] += sample[k]

            # Slice into fixed chunks
            while len(buffer["input_ids"]) > self.chunk_size:
                self.samples.append({k: v[:self.chunk_size] for k, v in buffer.items()})
                # Remove used tokens from buffer
                buffer = {k: v[self.chunk_size:] for k, v in buffer.items()}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        # Professional return of tensors for the PyTorch DataLoader
        return {k: torch.tensor(v, dtype=torch.long) for k, v in self.samples[idx].items()}
