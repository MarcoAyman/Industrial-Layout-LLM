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
        
        progress_bar = tqdm(eval_dataloader, desc="Evaluating", colour="green", leave=False)

        with torch.no_grad():
            for batch in progress_bar:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)

                # Using the modern torch.amp.autocast recommended by your warning
                with autocast('cuda', enabled=self.cfg.training.mixed_precision):
                    outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    loss = outputs.loss
                    total_loss += loss.item()

                # Safety check for decoding
                if outputs.logits is not None:
                    preds = torch.argmax(outputs.logits, dim=-1)
                    try:
                        decoded = self.tokenizer.batch_decode(preds, skip_special_tokens=True)
                        if decoded:
                            eval_predictions.extend(decoded)
                    except Exception as e:
                        print(f"⚠️ Decoding Warning: {e}")

        avg_loss = total_loss / len(eval_dataloader) if len(eval_dataloader) > 0 else 0
        perplexity = torch.exp(torch.tensor(avg_loss)).item()
        
        return avg_loss, perplexity, eval_predictions
