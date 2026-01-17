import wandb

class TrainingLogger:
    def __init__(self, config):
        self.cfg = config
        # Initialize Weights & Biases Dashboard
        wandb.init(
            project="LayoutLLM-Industrial",
            config=dict(config)
        )

    def log_step(self, step, loss, lr, epoch):
        """Logs real-time metrics for every training step to the dashboard."""
        wandb.log({
            "train/loss": loss,
            "train/learning_rate": lr,
            "epoch": epoch
        }, step=step)

    def log_epoch_summary(self, epoch, train_loss, val_loss, perplexity):
        """Prints a clean summary to the terminal and logs to the dashboard."""
        print(f"\n" + "="*40)
        print(f"📊 EPOCH {epoch} COMPLETE")
        print(f"  > Avg Train Loss: {train_loss:.4f}")
        print(f"  > Avg Val Loss:   {val_loss:.4f}")
        print(f"  > Perplexity:     {perplexity:.2f}")
        print("="*40 + "\n")

        wandb.log({
            "val/loss": val_loss,
            "val/perplexity": perplexity,
            "train/epoch_avg_loss": train_loss
        })

    def log_predictions(self, predictions, num_to_show=3):
        """Logs sample model outputs to the dashboard to see generation quality."""
        # Create a table to visualize text in the W&B dashboard
        table = wandb.Table(data=[[p] for p in predictions[:num_to_show]], columns=["Generated_Layout_JSON"])
        wandb.log({"eval/samples": table})
