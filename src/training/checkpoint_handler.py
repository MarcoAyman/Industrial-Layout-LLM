import torch
import os
import glob

class CheckpointHandler:
    def __init__(self, config, device):
        self.cfg = config
        self.device = device
        # Use the specific checkpoints_dir from config
        self.checkpoint_dir = self.cfg.training.checkpoints_dir
        os.makedirs(self.checkpoint_dir, exist_ok=True)

    def find_latest_checkpoint(self):
        """Finds the most recently modified .pt file in the checkpoint directory."""
        checkpoint_files = glob.glob(os.path.join(self.checkpoint_dir, "*.pt"))
        if not checkpoint_files:
            return None
        # Returns the file with the latest modification time
        return max(checkpoint_files, key=os.path.getmtime)

    def save(self, model, optimizer, scheduler, scaler, epoch, step, loss, name):
        """Saves the complete training state."""
        checkpoint_path = os.path.join(self.checkpoint_dir, f"{name}.pt")
        
        state = {
            'epoch': epoch,
            'step': step,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'loss': loss,
        }
        
        if scaler is not None:
            state['scaler_state_dict'] = scaler.state_dict()
            
        torch.save(state, checkpoint_path)
        print(f"💾 Checkpoint saved: {checkpoint_path}")

    def load(self, model, optimizer, scheduler, scaler):
        """Loads state and returns the epoch to resume from."""
        latest_path = self.find_latest_checkpoint()
        if not latest_path:
            print(f"🆕 No checkpoints found in {self.checkpoint_dir}. Starting fresh.")
            return 0
        
        print(f"🔄 Resuming from: {latest_path}")
        checkpoint = torch.load(latest_path, map_location=self.device)
        
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        if scaler is not None and 'scaler_state_dict' in checkpoint:
            scaler.load_state_dict(checkpoint['scaler_state_dict'])
            
        return checkpoint['epoch']
