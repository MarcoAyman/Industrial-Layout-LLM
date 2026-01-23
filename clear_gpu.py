import torch
import gc
import os

def professional_vram_cleanup():
    """
    Performs a deep clean of the GPU VRAM by deleting references, 
    running garbage collection, and emptying the CUDA cache.
    """
    print("🧹 Starting Deep VRAM Cleanup...")
    
    # 1. Clear out Python's garbage collector (handles circular references)
    gc.collect()
    
    # 2. Clear PyTorch's internal cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect() # Clears inter-process communication memory
        
        # Reset peak memory stats so your next run starts with a clean log
        torch.cuda.reset_peak_memory_stats()
        
        allocated = torch.cuda.memory_allocated() / (1024**2)
        reserved = torch.cuda.memory_reserved() / (1024**2)
        print(f"✅ GPU Memory Cleared.")
        print(f"   - Currently Allocated: {allocated:.2f} MB")
        print(f"   - Currently Reserved:  {reserved:.2f} MB")
    else:
        print("❓ No CUDA device detected.")

# Usage
if __name__ == "__main__":
    professional_vram_cleanup()
