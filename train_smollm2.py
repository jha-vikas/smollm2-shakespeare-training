"""
SmolLM2-135M Training Script
Trains for 5000 steps, saves checkpoint, then resumes for 50 more steps
"""
import os
import math
import time
from dataclasses import dataclass
import torch
import torch.nn as nn
from torch.nn import functional as F
import tiktoken

# Import our SmolLM2 model
from smollm2_model import SmolLM2, SmolLM2Config, count_parameters


# Device setup (works on both M3 Max and NVIDIA)
device = 'cpu'
if torch.cuda.is_available():
    device = 'cuda'
    # NVIDIA-specific optimizations
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')  # Enable TF32
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = "mps"

print(f"Using device: {device}")

# Seed for reproducibility
torch.manual_seed(1337)
if torch.cuda.is_available():
    torch.cuda.manual_seed(1337)


class DataLoaderLite:
    """Simple data loader for Shakespeare text"""
    def __init__(self, B, T, file_path='input.txt'):
        self.B = B
        self.T = T
        
        # Load tokens from disk
        with open(file_path, 'r') as f:
            text = f.read()
        
        # Tokenize using GPT-2 tokenizer
        # Note: SmolLM2 uses a different tokenizer, but for training demonstration we'll use this
        enc = tiktoken.get_encoding('gpt2')
        tokens = enc.encode(text)
        self.tokens = torch.tensor(tokens)
        self.enc = enc
        
        print(f'Loaded {len(self.tokens)} tokens')
        print(f'1 epoch = {len(self.tokens) // (B * T)} batches')
        
        self.current_position = 0
    
    def next_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.current_position: self.current_position + B * T + 1]
        
        # Handle vocabulary size mismatch (GPT-2 tokenizer vs SmolLM2 vocab)
        # Clip tokens to SmolLM2's vocab size
        buf = torch.clamp(buf, 0, 49151)
        
        x = (buf[:-1]).view(B, T)
        y = (buf[1:]).view(B, T)
        
        self.current_position += B * T
        if self.current_position + (B * T + 1) > len(self.tokens):
            self.current_position = 0
        
        return x, y


def get_lr(it, max_lr=3e-4, min_lr=3e-5, warmup_steps=100, max_steps=5000):
    """Cosine learning rate schedule with linear warmup"""
    # Linear warmup
    if it < warmup_steps:
        return max_lr * (it + 1) / warmup_steps
    # Constant at end
    if it > max_steps:
        return min_lr
    # Cosine decay
    decay_ratio = (it - warmup_steps) / (max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def generate_sample(model, enc, prompt="ROMEO:", max_len=100, device='cpu'):
    """Generate text sample from the model"""
    model.eval()
    tokens = enc.encode(prompt)
    # Clip to vocab size
    tokens = [min(t, 49151) for t in tokens]
    x = torch.tensor(tokens).unsqueeze(0).to(device)
    
    with torch.no_grad():
        while x.size(1) < max_len:
            logits, _ = model(x)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            # Top-k sampling
            topk_probs, topk_indices = torch.topk(probs, 50, dim=-1)
            ix = torch.multinomial(topk_probs, 1)
            xcol = torch.gather(topk_indices, -1, ix)
            x = torch.cat((x, xcol), dim=1)
    
    model.train()
    # Decode with error handling for vocab mismatch
    try:
        return enc.decode(x[0].tolist())
    except:
        return enc.decode([min(t, 50256) for t in x[0].tolist()])


def save_checkpoint(model, optimizer, scheduler, step, loss, filepath):
    """Save complete training state"""
    checkpoint = {
        'step': step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'rng_state': torch.get_rng_state().cpu(),  # Move to CPU for saving
        'loss': loss,
    }
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to {filepath}")


def load_checkpoint(model, optimizer, scheduler, filepath, device):
    """Load complete training state"""
    checkpoint = torch.load(filepath, map_location='cpu')  # Load to CPU first
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    if scheduler and checkpoint['scheduler_state_dict']:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    if 'rng_state' in checkpoint:
        # RNG state must be on CPU
        rng_state = checkpoint['rng_state']
        if not isinstance(rng_state, torch.ByteTensor):
            rng_state = rng_state.cpu()
        torch.set_rng_state(rng_state)
    
    # Move model to correct device after loading
    model.to(device)
    
    print(f"Checkpoint loaded from {filepath}")
    print(f"Resuming from step {checkpoint['step'] + 1}, loss: {checkpoint['loss']:.6f}")
    return checkpoint['step']


def train(resume_from_checkpoint=None):
    """Main training function"""
    
    # Initialize model
    config = SmolLM2Config()
    model = SmolLM2(config)
    model.to(device)
    
    # Try to compile on NVIDIA (will be ignored on M3)
    if device == 'cuda':
        try:
            model = torch.compile(model)
            print("Model compiled with torch.compile")
        except:
            print("torch.compile not available, using eager mode")
    
    # Print parameter count
    param_breakdown = count_parameters(model)
    print("\nParameter Breakdown:")
    for name, count in param_breakdown.items():
        print(f"  {name}: {count:,}")
    print()
    
    # Data loader
    train_loader = DataLoaderLite(B=8, T=256)
    
    # Optimizer with fused option for speed
    try:
        optimizer = torch.optim.AdamW(
            model.parameters(), 
            lr=3e-4, 
            betas=(0.9, 0.95), 
            eps=1e-8,
            fused=True  # Faster on NVIDIA
        )
        print("Using fused AdamW")
    except:
        optimizer = torch.optim.AdamW(
            model.parameters(), 
            lr=3e-4, 
            betas=(0.9, 0.95), 
            eps=1e-8
        )
        print("Using standard AdamW")
    
    # Learning rate scheduler (simple wrapper for get_lr function)
    class LRScheduler:
        def __init__(self):
            self.step_count = 0
        def step(self):
            self.step_count += 1
        def state_dict(self):
            return {'step_count': self.step_count}
        def load_state_dict(self, state):
            self.step_count = state['step_count']
    
    scheduler = LRScheduler()
    
    # Resume from checkpoint if provided
    start_step = 0
    if resume_from_checkpoint and os.path.exists(resume_from_checkpoint):
        start_step = load_checkpoint(model, optimizer, scheduler, resume_from_checkpoint, device)
        start_step += 1  # Start from next step
    
    # Training configuration
    max_steps = 5000 if not resume_from_checkpoint else start_step + 50
    device_type = "cuda" if device == "cuda" else "mps" if device == "mps" else "cpu"
    
    print(f"\nStarting training from step {start_step} to {max_steps}...")
    print(f"Device type for autocast: {device_type}")
    print("=" * 70)
    
    # Training loop
    for step in range(start_step, max_steps):
        t0 = time.time()
        
        # Set learning rate
        lr = get_lr(step)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        
        # Get batch
        x, y = train_loader.next_batch()
        x, y = x.to(device), y.to(device)
        
        optimizer.zero_grad()
        
        # Mixed precision training
        if device_type in ['cuda', 'mps']:
            try:
                with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                    logits, loss = model(x, y)
            except:
                # Fallback if autocast not supported
                logits, loss = model(x, y)
        else:
            logits, loss = model(x, y)
        
        loss.backward()
        
        # Gradient clipping
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        
        optimizer.step()
        scheduler.step()
        
        # Synchronize for accurate timing on M3
        if device == "mps":
            torch.mps.synchronize()
        elif device == "cuda":
            torch.cuda.synchronize()
        
        t1 = time.time()
        dt = (t1 - t0) * 1000  # ms
        
        # Print progress every 10 steps
        if step % 10 == 0:
            print(f"step {step:5d} | loss: {loss.item():.6f} | lr: {lr:.2e} | norm: {norm:.4f} | dt: {dt:.2f}ms")
        
        # Generate sample every 500 steps
        if step % 500 == 0 or step == max_steps - 1:
            print(f"\n{'='*70}")
            print(f"Sample generation at step {step}:")
            sample = generate_sample(model, train_loader.enc, "ROMEO:", max_len=150, device=device)
            print(sample)
            print(f"{'='*70}\n")
        
        # Save checkpoint at step 5000 (if we're in the first training run)
        if step == 4999 and not resume_from_checkpoint:
            save_checkpoint(model, optimizer, scheduler, step, loss.item(), 'checkpoint_5000.pt')
            print(f"\n{'='*70}")
            print("CHECKPOINT SAVED AT STEP 5000")
            print(f"{'='*70}\n")
    
    # Final checkpoint
    final_step = max_steps - 1
    print(f"\nTraining completed at step {final_step}")
    print(f"Final loss: {loss.item():.6f}")
    
    # Save final model
    if resume_from_checkpoint:
        torch.save(model.state_dict(), "smollm2_final.pt")
        print("Final model saved to smollm2_final.pt")
    
    return model


if __name__ == "__main__":
    import sys
    
    print("=" * 70)
    print("SmolLM2-135M Training")
    print("=" * 70)
    
    # Check if we're resuming
    if len(sys.argv) > 1 and sys.argv[1] == '--resume':
        print("\nMODE: Resuming from checkpoint for 50 more steps")
        print("=" * 70)
        model = train(resume_from_checkpoint='checkpoint_5000.pt')
    else:
        print("\nMODE: Fresh training for 5000 steps")
        print("=" * 70)
        model = train()
        print("\n" + "=" * 70)
        print("FIRST TRAINING PHASE COMPLETE")
        print("To resume for 50 more steps, run:")
        print("  python -u train_smollm2.py --resume | tee training_log_resume.txt")
        print("=" * 70)

