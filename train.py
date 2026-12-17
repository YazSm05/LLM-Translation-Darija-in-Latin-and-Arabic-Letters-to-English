import os
import math
import numpy as np
import torch
from tokenizers import Tokenizer
from model import GPT, GPTConfig

# Hyperparameters
batch_size = 64
block_size = 64
max_iters = 5000
eval_interval = 250
learning_rate = 6e-4
min_lr = 6e-5
warmup_iters = 200
device = 'cuda' if torch.cuda.is_available() else 'cpu'
data_dir = os.path.dirname(os.path.abspath(__file__))

print(f"Training on device: {device}")

tokenizer = Tokenizer.from_file(os.path.join(data_dir, "tokenizer.json"))
eot_id = tokenizer.token_to_id("<|endoftext|>")
pad_id = tokenizer.token_to_id("<|pad|>")
assert eot_id is not None and pad_id is not None, "Special tokens missing from tokenizer"
arrow_ids = tokenizer.encode(" -> TIF:").ids


def load_entries(split):
    """Split flat .bin stream back into individual dictionary entries."""
    raw = np.memmap(os.path.join(data_dir, f"{split}.bin"), dtype=np.uint16, mode="r")
    eot_positions = np.where(raw == eot_id)[0]
    entries = []
    start = 0
    for end in eot_positions:
        seq = raw[start : end + 1].astype(np.int64)
        if 2 < len(seq) <= block_size + 1:
            entries.append(seq)
        start = end + 1
    return entries


train_entries = load_entries("train")
val_entries = load_entries("val")


def find_subsequence(seq, sub):
    n, m = len(seq), len(sub)
    for i in range(n - m + 1):
        if np.array_equal(seq[i : i + m], sub):
            return i + m
    return 0


def get_batch(split):
    entries = train_entries if split == "train" else val_entries
    idxs = np.random.randint(0, len(entries), size=batch_size)

    x_batch = np.full((batch_size, block_size), pad_id, dtype=np.int64)
    y_batch = np.full((batch_size, block_size), -1, dtype=np.int64)

    for row, idx in enumerate(idxs):
        seq = entries[idx]
        x_seq = seq[:-1]
        y_seq = seq[1:]
        length = len(x_seq)

        x_batch[row, :length] = x_seq
        y_batch[row, :length] = y_seq

        # Mask out French prompt so loss is computed only on Tifinagh target
        tif_start = find_subsequence(y_seq, arrow_ids)
        if tif_start > 0:
            y_batch[row, :tif_start] = -1

    return torch.from_numpy(x_batch).to(device), torch.from_numpy(y_batch).to(device)


def get_lr(it):
    if it < warmup_iters:
        return learning_rate * (it + 1) / warmup_iters
    decay_ratio = (it - warmup_iters) / max(1, max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


config = GPTConfig(
    block_size=block_size,
    vocab_size=4096,
    n_layer=4,
    n_head=4,
    n_embd=256,
    dropout=0.15,
    bias=False
)

model = GPT(config).to(device)
optimizer = model.configure_optimizers(weight_decay=0.1, learning_rate=learning_rate, betas=(0.9, 0.95), device_type=device)

best_val_loss = float("inf")
ckpt_path = os.path.join(data_dir, "fr_to_tifinagh.pt")
iter_num = 0

try:
    for iter_num in range(max_iters):
        lr = get_lr(iter_num)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        if iter_num % eval_interval == 0:
            model.eval()
            with torch.no_grad():
                val_losses = [model(*get_batch("val"))[1].item() for _ in range(10)]
                val_loss = sum(val_losses) / len(val_losses)
            print(f"Step {iter_num:4d} | lr {lr:.2e} | val loss {val_loss:.4f}")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), ckpt_path)
            model.train()

        xb, yb = get_batch("train")
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    print(f"Training complete! Best val loss: {best_val_loss:.4f} (saved to {ckpt_path})")

except KeyboardInterrupt:
    print(f"\nTraining interrupted at step {iter_num}. Saving emergency checkpoint...")
    torch.save(model.state_dict(), os.path.join(data_dir, "fr_to_tifinagh_interrupted.pt"))