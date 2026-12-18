import os
import urllib.request
import torch
from model import MiniGPT

# --- Hyperparameters ---
BATCH_SIZE = 32
BLOCK_SIZE = 128      # Context length
MAX_ITERS = 3000      # Training steps
EVAL_INTERVAL = 300
EVAL_ITERS = 50
LEARNING_RATE = 3e-4
N_EMBD = 128
N_HEAD = 4
N_LAYER = 4
DROPOUT = 0.1
DATA_FILE = "input.txt"
CHECKPOINT_FILE = "checkpoint.pt"

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)

# --- 1. Load or Download Dataset (Tiny Shakespeare) ---
if not os.path.exists(DATA_FILE):
    print("Downloading Tiny Shakespeare dataset...")
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    urllib.request.urlretrieve(url, DATA_FILE)

with open(DATA_FILE, "r", encoding="utf-8") as f:
    text = f.read()

# --- 2. Character-Level Tokenizer ---
chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: "".join([itos[i] for i in l])

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]


def get_batch(split: str):
    source = train_data if split == "train" else val_data
    ix = torch.randint(len(source) - BLOCK_SIZE, (BATCH_SIZE,))
    x = torch.stack([source[i : i + BLOCK_SIZE] for i in ix])
    y = torch.stack([source[i + 1 : i + BLOCK_SIZE + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model):
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


# --- 3. Initialize Model & Optimizer ---
config = {
    "vocab_size": vocab_size,
    "block_size": BLOCK_SIZE,
    "n_embd": N_EMBD,
    "n_head": N_HEAD,
    "n_layer": N_LAYER,
    "dropout": DROPOUT,
}

model = MiniGPT(**config).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

param_count = sum(p.numel() for p in model.parameters()) / 1e6
print(f"Training on {device} | Parameters: {param_count:.2f}M | Vocab size: {vocab_size}")

# --- 4. Training Loop ---
for step in range(MAX_ITERS + 1):
    if step % EVAL_INTERVAL == 0 or step == MAX_ITERS:
        losses = estimate_loss(model)
        print(f"Step {step:4d} | train loss: {losses['train']:.4f} | val loss: {losses['val']:.4f}")

    xb, yb = get_batch("train")
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# --- 5. Save Checkpoint ---
checkpoint = {
    "model_state_dict": model.state_dict(),
    "config": config,
    "stoi": stoi,
    "itos": itos,
}
torch.save(checkpoint, CHECKPOINT_FILE)
print(f"Model saved to {CHECKPOINT_FILE}")