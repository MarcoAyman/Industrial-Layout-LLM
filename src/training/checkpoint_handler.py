import torch
import os
import glob
from peft import get_peft_model_state_dict, set_peft_model_state_dict

class CheckpointHandler:
    def __init__(self, config, device):
        self.cfg = config
        self.device = device
        
        # Professional fix: Ensure checkpoints folder is in the project root
        self.root_dir = os.getcwd() 
        self.checkpoint_dir = os.path.join(self.root_dir, "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)

    def find_latest_checkpoint(self):
        """Finds the most recently modified .pt file in the checkpoint directory."""
        checkpoint_files = glob.glob(os.path.join(self.checkpoint_dir, "*.pt"))
        if not checkpoint_files:
            return None
        # Sort by modification time to get the absolute latest file
        return max(checkpoint_files, key=os.path.getmtime)

    def save(self, model, optimizer, scheduler, scaler, epoch, step, loss, name):
        """Saves only the LoRA adapters and training state to avoid quantization errors."""
        checkpoint_path = os.path.join(self.checkpoint_dir, f"{name}.pt")
        
        # CRITICAL FIX: Extract only the trainable LoRA weights (adapters)
        # This prevents saving bitsandbytes quantization maps which cause reload errors
        lora_state_dict = get_peft_model_state_dict(model)
        
        state = {
            'epoch': epoch,
            'step': step,
            'model_state_dict': lora_state_dict,  # Only ~50MB instead of 2GB+
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'loss': loss,
        }
        
        if scaler is not None:
            state['scaler_state_dict'] = scaler.state_dict()
            
        torch.save(state, checkpoint_path)
        print(f"💾 Checkpoint saved (LoRA Adapters Only): {checkpoint_path}")

    def load(self, model, optimizer, scheduler, scaler):
        """Loads LoRA state and returns (epoch, step) to resume from."""
        latest_path = self.find_latest_checkpoint()
        if not latest_path:
            print(f"🆕 No checkpoints found in {self.checkpoint_dir}. Starting fresh.")
            return 0, 0
        
        print(f"🔄 Resuming from: {latest_path}")
        checkpoint = torch.load(latest_path, map_location=self.device)
        
        # CRITICAL FIX: Use PEFT-specific loader to inject weights into the quantized base
        set_peft_model_state_dict(model, checkpoint['model_state_dict'])
        
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        if scaler is not None and 'scaler_state_dict' in checkpoint:
            scaler.load_state_dict(checkpoint['scaler_state_dict'])
            
        return checkpoint.get('epoch', 0), checkpoint.get('step', 0)
