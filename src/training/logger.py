import wandb

class TrainingLogger:
    def __init__(self, config):
        self.cfg = config
        self.raw_step_counter = 0     
        self.accum_step_counter = 0   
        
        wandb.init(project="LayoutLLM-Industrial", config=dict(config), resume="allow")
        
        wandb.define_metric("steps/raw")
        wandb.define_metric("steps/accumulated")
        wandb.define_metric("train/loss_raw", step_metric="steps/raw")
        wandb.define_metric("train/loss_after_accum", step_metric="steps/accumulated")

    def log_step(self, raw_loss, epoch, is_accum_step):
        self.raw_step_counter += 1
        wandb.log({
            "steps/raw": self.raw_step_counter,
            "train/loss_raw": raw_loss,
            "train/epoch": epoch
        })

        if is_accum_step:
            self.accum_step_counter += 1
            wandb.log({
                "steps/accumulated": self.accum_step_counter,
                "train/loss_after_accum": raw_loss 
            })

    def log_epoch_summary(self, epoch, val_loss, perplexity):
        wandb.log({
            "steps/raw": self.raw_step_counter,
            "val/loss": val_loss,
            "val/perplexity": perplexity
        })
        print(f"\n✅ Epoch {epoch} - Val Loss: {val_loss:.4f} | Perplexity: {perplexity:.2f}\n")

    def log_predictions(self, predictions, num_to_show=3):
        """Logs sample model outputs to a W&B Table for visual inspection."""
        if not predictions:
            return
            
        # Create a table to visualize generation quality in the dashboard
        table = wandb.Table(columns=["Generated_Layout_JSON"])
        for p in predictions[:num_to_show]:
            table.add_data(str(p))
            
        wandb.log({
            "steps/raw": self.raw_step_counter,
            "eval/samples": table
        })
