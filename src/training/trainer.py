import torch
import os
from tqdm import tqdm
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import StepLR
from .logger import TrainingLogger
from .evaluator import LayoutEvaluator

class LayoutTrainer:
    def __init__(self, model, tokenizer, config):
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = config
        self.device = config.training.device
        
        # Initialize modular logger and evaluator
        self.logger = TrainingLogger(config)
        self.evaluator = LayoutEvaluator(model, tokenizer, config)
        
        # Professional standard: AdamW with weight decay
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=float(config.training.lr),
            weight_decay=float(config.training.weight_decay),
        )
        self.scheduler = StepLR(self.optimizer, step_size=1, gamma=config.training.gamma)
        self.scaler = GradScaler('cuda', enabled=config.training.mixed_precision)

    def save_checkpoint(self, num_epochs, step, loss, checkpoint_name):
        """Saves intermediate state to resume training after a crash."""
        checkpoint_dir = os.path.join(self.cfg.training.output_dir, "checkpoints")
        os.makedirs(checkpoint_dir, exist_ok=True)
        checkpoint_path = os.path.join(checkpoint_dir, f"{checkpoint_name}.pt")
        
        torch.save({
            'num_epochs': num_epochs,
            'step': step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'scaler_state_dict': self.scaler.state_dict() if self.cfg.training.mixed_precision else None,
            'loss': loss,
        }, checkpoint_path)
        print(f"💾 Checkpoint saved: {checkpoint_path}")

    def train(self, train_dataloader, eval_dataloader):
        """Main training engine with 25% checkpoints and performance tracking."""
        total_steps = len(train_dataloader)
        checkpoint_interval = max(1, total_steps // 4) # Trigger save 4 times per epoch
        
        # Initialize results history to return to train_main.py
        history = {
            "train_loss": [],
            "val_loss": [],
            "perplexity": [],
            "checkpoints": []
        }
        
        for num_epochs_idx in range(self.cfg.training.num_epochs):
            num_epochs = num_epochs_idx + 1
            self.model.train()
            epoch_loss = 0.0
            progress_bar = tqdm(train_dataloader, desc=f"Epoch {num_epochs}", colour="blue")

            for step, batch in enumerate(progress_bar):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)

                with autocast('cuda', enabled=self.cfg.training.mixed_precision):
                    outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    loss = outputs.loss / self.cfg.training.gradient_accumulation_steps

                self.scaler.scale(loss).backward()

                if (step + 1) % self.cfg.training.gradient_accumulation_steps == 0:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
                    
                    actual_loss = loss.item() * self.cfg.training.gradient_accumulation_steps
                    self.logger.log_step(step, actual_loss, self.optimizer.param_groups[0]['lr'], num_epochs)
                    epoch_loss += actual_loss

                # Logic for 25% checkpoints
                if (step + 1) % checkpoint_interval == 0:
                    pct = int(((step + 1) / total_steps) * 100)
                    ckpt_name = f"ckpt_ep{num_epochs}_{pct}pct"
                    self.save_checkpoint(num_epochs, step, loss.item(), ckpt_name)
                    history["checkpoints"].append(ckpt_name)

                progress_bar.set_postfix({"Loss": f"{loss.item():.4f}"})

            # End of Epoch: Update LR and Run Evaluation
            self.scheduler.step()
            avg_train_loss = epoch_loss / (total_steps / self.cfg.training.gradient_accumulation_steps)
            val_loss, perplexity, eval_preds = self.evaluator.run(eval_dataloader)
            
            # Store epoch metrics in history
            history["train_loss"].append(avg_train_loss)
            history["val_loss"].append(val_loss)
            history["perplexity"].append(perplexity)
            
            self.logger.log_epoch_summary(num_epochs, avg_train_loss, val_loss, perplexity)
            self.logger.log_predictions(eval_preds)

        return history # Now train_main.py receives the metrics dictionary

    def save_model(self, save_directory):
        """Final save: Merges LoRA weights for inference."""
        print("🏁 Finalizing: Merging LoRA weights into base model...")
        merged_model = self.model.merge_and_unload() 
        os.makedirs(save_directory, exist_ok=True)
        merged_model.save_pretrained(save_directory)
        self.tokenizer.save_pretrained(save_directory)
        print(f"✅ FINAL MODEL SAVED TO: {save_directory}")
