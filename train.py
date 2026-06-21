"""
train.py

Your original training script, with three additions so you can produce the
graphs you asked for:

  1. A real train/val split (last 10% of input.txt tokens held out as val)
  2. Periodic validation loss (averaged over a few val batches)
  3. Periodic HellaSwag eval (completion-loss style: for each of the 4
     candidate endings we compute the model's cross-entropy loss over just
     the ending tokens, and pick the lowest-loss candidate - no sampling,
     no generation)

Everything is appended to log.txt as "<step> <kind> <value>" lines
(kind is one of: train, val, hella) so plot_results.py can parse it.

NOTE on HellaSwag during training: running the full 10,042-example val set
every eval interval would dominate your training time on a tiny TPU job, so
periodic in-training checks use HELLASWAG_EVAL_LIMIT examples by default.
Run eval_hellaswag.py separately after training for the full, official
10,042-example number to compare against published GPT-2 baselines.
"""

import os
import math
import time
import inspect

import torch
from torch.nn import functional as F
import tiktoken

from model import GPT, GPTConfig
import hellaswagUtils as hs

device = 'cpu'
if torch.cuda.is_available():
    device = 'cuda'

# ----------------------------------------------------------------------------
# config

VAL_FRACTION = 0.1          # fraction of input.txt held out for validation
VAL_LOSS_STEPS = 20         # micro-batches averaged for each val loss estimate
EVAL_VAL_INTERVAL = 100      # compute val loss every N steps
EVAL_HELLA_INTERVAL = 100   # run a (partial) hellaswag check every N steps
HELLASWAG_EVAL_LIMIT = 1000  # examples used for the in-training quick check
LOG_FILE = "log.txt"

# wipe the log at the start of a fresh run, but keep it if we're resuming
# (decided below once we know start_step)


class DataLoader:
    """Same as your original loader, but now supports a held-out val split.
    Both splits come from the same input.txt: the first (1-VAL_FRACTION)
    of tokens are 'train', the last VAL_FRACTION are 'val'."""

    def __init__(self, B, T, split='train', val_fraction=VAL_FRACTION):
        assert split in ('train', 'val')
        self.B = B
        self.T = T
        self.split = split

        with open('input.txt', 'r', encoding='utf-8') as f:
            text = f.read()
        enc = tiktoken.get_encoding('gpt2')
        all_tokens = torch.tensor(enc.encode(text))

        split_idx = int(len(all_tokens) * (1 - val_fraction))
        if split == 'train':
            self.tokens = all_tokens[:split_idx]
        else:
            self.tokens = all_tokens[split_idx:]

        print(f"[{split}] length of text tokens is {len(self.tokens)}")
        if split == 'train':
            print(f"epoch 1 is {len(self.tokens) // (B * T)} batches")

        self.currentPos = 0

    def next_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.currentPos: self.currentPos + B * T + 1]
        x = buf[:-1].view(B, T)
        y = buf[1:].view(B, T)

        self.currentPos += B * T
        if self.currentPos + B * T + 1 > len(self.tokens):
            self.currentPos = 0
        return x, y


def log(line):
    print(line)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")


def strip_compiled_prefix(state_dict):
    """If a checkpoint was saved from a torch.compile()-wrapped model, its
    keys are all prefixed with '_orig_mod.'. Strip it so it loads into a
    plain GPT module either way. No-op if the prefix isn't present."""
    if any(k.startswith("_orig_mod.") for k in state_dict.keys()):
        state_dict = {k[len("_orig_mod."):]: v for k, v in state_dict.items()}
    return state_dict


@torch.no_grad()
def estimate_val_loss(model, val_loader, steps=VAL_LOSS_STEPS):
    model.eval()
    losses = torch.zeros(steps)
    for i in range(steps):
        x, y = val_loader.next_batch()
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type='xla', dtype=torch.bfloat16):
            _, loss = model(x, y)
        losses[i] = loss.detach()
    torch.cuda.synchronize()
    model.train()
    return losses.mean().item()


@torch.no_grad()
def quick_hellaswag_eval(model, limit=HELLASWAG_EVAL_LIMIT):
    """Completion-loss HellaSwag check on a subset of the val split, for
    use during training. For the full official number, run
    eval_hellaswag.py after training."""
    model.eval()
    num_correct_norm = 0
    num_total = 0
    for example in hs.iter_examples("val", limit=limit):
        tokens, mask, label = hs.render_example(example)
        tokens = tokens.to(device)
        mask = mask.to(device)
        with torch.autocast(device_type='xla', dtype=torch.bfloat16):
            logits, _ = model(tokens)
        _, pred_norm, _ = hs.pick_most_likely(tokens, mask, logits)
        num_total += 1
        num_correct_norm += int(pred_norm == label)
    torch.cuda.synchronize()
    model.train()
    return num_correct_norm / num_total if num_total > 0 else 0.0


# ----------------------------------------------------------------------------
# model + data

model = GPT(GPTConfig(vocab_size=50304))
model.to(device)


total_batch_size = 2048
B = 2 # micro batch size
T = 1024
assert total_batch_size % (B * T) == 0, "Make sure the batch size is multiple of total_batch_size"
grad_accumulated_step = total_batch_size // (B * T)
print(f"cal grad_accumulated_step: {grad_accumulated_step}")

train_loader = DataLoader(B, T, split='train')
val_loader = DataLoader(B, T, split='val')

max_lr = 6e-4
min_lr = max_lr * 0.1
warmup_steps = 100
max_steps = 1000


def get_lr(it):
    if it < warmup_steps:
        return max_lr * (it + 1) / warmup_steps
    if it > max_steps:
        return min_lr
    decay_ratio = (it - warmup_steps) / (max_steps - warmup_steps)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + (max_lr - min_lr) * coeff


optimizer = model.configure_optimizer(weight_decay=0.1, learning_rate=6e-4, device=device)

# ----------------------------------------------------------------------------
# resume from checkpoint if present

start_step = 0

if os.path.exists("checkpoint.pt"):
    checkpoint = torch.load("checkpoint.pt")
    model.load_state_dict(strip_compiled_prefix(checkpoint['model']))
    optimizer.load_state_dict(checkpoint['optimizer'])
    start_step = checkpoint['step'] + 1
    print(f"Resuming from step {start_step}")
    if 'loss' in checkpoint:
        print(f"Previous loss: {checkpoint['loss']}")
else:
    print("No checkpoint found. Starting from scratch.")
    # fresh run -> fresh log file
    if os.path.exists(LOG_FILE):
        os.remove(LOG_FILE)

# ----------------------------------------------------------------------------
# training loop

for step in range(start_step, max_steps):
    t0 = time.time()
    last_step = (step == max_steps - 1)

    loss_accum = 0
    optimizer.zero_grad()
    for micro_step in range(grad_accumulated_step):
        x, y = train_loader.next_batch()
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type='xla', dtype=torch.bfloat16):
            logits, loss = model(x, y)
        loss = loss / grad_accumulated_step
        loss_accum += loss.detach()
        loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

    lr = get_lr(step)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    optimizer.step()
    torch.cuda.synchronize()
    t1 = time.time()
    dt = (t1 - t0) * 1000
    tokens_sec = (train_loader.B * train_loader.T * grad_accumulated_step) / (t1 - t0)
    train_loss_val = loss_accum.item()
    print(f"steps = {step}, learning_rate = {lr:.4e}, loss = {train_loss_val:.6f}, "
          f"norm = {norm:.4f}, dt = {dt:.2f}ms, tok/sec = {tokens_sec:.3f}")
    log(f"{step} train {train_loss_val:.6f}")

    # ---- validation loss ----
    if step % EVAL_VAL_INTERVAL == 0 or last_step:
        val_loss_val = estimate_val_loss(model, val_loader)
        print(f"  -> val loss = {val_loss_val:.6f}")
        log(f"{step} val {val_loss_val:.6f}")

    # ---- hellaswag (quick, subsampled) ----
    if (step > 0 and step % EVAL_HELLA_INTERVAL == 0) or last_step:
        acc_norm = quick_hellaswag_eval(model)
        print(f"  -> hellaswag acc_norm (n={HELLASWAG_EVAL_LIMIT}) = {acc_norm:.4f}")
        log(f"{step} hella {acc_norm:.4f}")

    if (step + 1) % 100 == 0:
        torch.save({
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'step': step,
        }, 'checkpoint.pt')
        print("Checkpoint saved.")

print("Training complete. Run `python eval_hellaswag.py` for the full "
      "10,042-example HellaSwag score, and `python plot_results.py` for graphs.")