import torch
import os
import json
from tqdm import tqdm
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import StepLR

from .logger import TrainingLogger
from .evaluator import LayoutEvaluator
from .checkpoint_handler import CheckpointHandler

class LayoutTrainer:
    def __init__(self, model, tokenizer, config):
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = config
        self.device = config.training.device
        
        self.logger = TrainingLogger(config)
        self.evaluator = LayoutEvaluator(model, tokenizer, config)
        self.checkpoint_handler = CheckpointHandler(config, self.device)
        
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=float(config.training.lr),
            weight_decay=float(config.training.weight_decay if hasattr(config.training, 'weight_decay') else 0.01)
        )
        self.scheduler = StepLR(self.optimizer, step_size=1, gamma=config.training.gamma)
        self.scaler = GradScaler('cuda', enabled=self.cfg.training.mixed_precision)

    def train(self, train_dataloader, eval_dataloader):
        # Resume setup
        start_epoch, start_step = self.checkpoint_handler.load(
            self.model, self.optimizer, self.scheduler, self.scaler
        )
        
        accum_steps = self.cfg.training.gradient_accumulation_steps
        total_steps = len(train_dataloader)
        checkpoint_interval = max(1, total_steps // 2) 

        # Initialize professional history tracking
        history = {
            "train_loss_raw": [],        # Every step
            "train_loss_accum": [],      # Every optimizer update
            "val_loss": [], 
            "perplexity": [], 
            "checkpoints": []
        }

        for epoch in range(start_epoch, self.cfg.training.num_epochs):
            self.model.train()
            display_epoch = epoch + 1
            progress_bar = tqdm(train_dataloader, desc=f"Epoch {display_epoch}", colour="blue")

            for step, batch in enumerate(progress_bar):
                if epoch == start_epoch and step <= start_step and start_step != 0:
                    continue

                # Forward pass
                with autocast('cuda', enabled=self.cfg.training.mixed_precision):
                    outputs = self.model(
                        input_ids=batch['input_ids'].to(self.device), 
                        attention_mask=batch['attention_mask'].to(self.device), 
                        labels=batch['labels'].to(self.device)
                    )
                    raw_loss_val = outputs.loss.item()
                    loss = outputs.loss / accum_steps

                # Backward pass
                self.scaler.scale(loss).backward()
                
                # Record raw loss
                history["train_loss_raw"].append(raw_loss_val)

                # LOGGING (Clean delegation)
                is_accum_step = ((step + 1) % accum_steps == 0)
                self.logger.log_step(
                    raw_loss=raw_loss_val,
                    epoch=display_epoch,
                    is_accum_step=is_accum_step
                )

                # Optimizer step (Gradient Accumulation)
                if is_accum_step:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
                    history["train_loss_accum"].append(raw_loss_val)

                # --- PHASE 2: PERIODIC CHECKPOINT (at 50% and 100% of epoch) ---
                if (step + 1) % checkpoint_interval == 0:
                    pct = int(((step + 1) / total_steps) * 100)
                    ckpt_name = f"ckpt_ep{display_epoch}_{pct}pct"
                    self.checkpoint_handler.save(
                        self.model, self.optimizer, self.scheduler, self.scaler, 
                        epoch, step, raw_loss_val, ckpt_name
                    )
                    history["checkpoints"].append(ckpt_name)

                progress_bar.set_postfix({"Loss": f"{raw_loss_val:.4f}"})

            # End of Epoch: Eval and Summary
            self.scheduler.step()
            val_loss, perplexity, eval_preds = self.evaluator.run(eval_dataloader)
            
            # Update history object
            history["val_loss"].append(val_loss)
            history["perplexity"].append(perplexity)
            
            self.logger.log_epoch_summary(display_epoch, val_loss, perplexity)
            self.logger.log_predictions(eval_preds)

        # Save training history to disk for later analysis
        history_path = os.path.join(self.cfg.training.training_results, "training_history.json")
        os.makedirs(os.path.dirname(history_path), exist_ok=True)
        with open(history_path, "w") as f:
            json.dump(history, f, indent=4)
        print(f"✅ Training history saved to: {history_path}")

        return history

    def save_model(self, save_directory):
        """Saves ONLY the adapters. This is the correct way for QLoRA."""
        print("🏁 Finalizing: Saving LoRA adapters...")
        os.makedirs(save_directory, exist_ok=True)
        
        # This saves adapter_model.safetensors and adapter_config.json
        self.model.save_pretrained(save_directory)
        self.tokenizer.save_pretrained(save_directory)
        print(f"✅ Adapters saved to: {save_directory}")
