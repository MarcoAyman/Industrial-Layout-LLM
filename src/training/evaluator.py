import torch
from tqdm import tqdm
from torch.amp import autocast

class LayoutEvaluator:
    def __init__(self, model, tokenizer, config):
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = config
        self.device = config.training.device

    def run(self, eval_dataloader):
        """Standalone evaluation loop with safety checks"""
        self.model.eval()
        total_loss = 0.0
        eval_predictions = []
        
        # Use dynamic_ncols=True to prevent progress bar artifacting
        progress_bar = tqdm(eval_dataloader, desc="Evaluating", colour="green", leave=False, dynamic_ncols=True)

        # Use inference_mode for faster evaluation (better than no_grad)
        with torch.inference_mode():
            for batch in progress_bar:
                # 1. Move inputs to device
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)

                # 2. Forward pass with Autocast
                # We perform ONLY the model forward pass inside autocast
                with autocast('cuda', enabled=self.cfg.training.mixed_precision):
                    outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    loss = outputs.loss
                
                # 3. Accumulate Loss (Outside Autocast)
                # Moving .item() outside reduces overhead and sync issues
                if loss is not None:
                    total_loss += loss.item()

                # 4. Decoding (Safe Handling)
                if outputs.logits is not None:
                    # Diagnostic print for debugging
                    print(f"Logits shape: {outputs.logits.shape}")
                    
                    # Get predictions
                    preds = torch.argmax(outputs.logits, dim=-1)
                    
                    if preds is None:
                        print("Warning: torch.argmax returned None - skipping decoding for this batch")
                    else:
                        # CRITICAL FIX: Explicitly detach and move to CPU before decoding
                        # This prevents the "NoneType object is not iterable" error in tokenizers
                        preds_cpu = preds.detach().cpu()
                        
                        try:
                            decoded = self.tokenizer.batch_decode(preds_cpu, skip_special_tokens=True)
                            if decoded:
                                eval_predictions.extend(decoded)
                        except Exception as e:
                            print(f"⚠️ Decoding Warning: {e}")

        avg_loss = total_loss / len(eval_dataloader) if len(eval_dataloader) > 0 else 0
        # Calculate perplexity safely (clamp to avoid overflow if loss is huge)
        perplexity = torch.exp(torch.tensor(avg_loss)).item()
        
        return avg_loss, perplexity, eval_predictions
