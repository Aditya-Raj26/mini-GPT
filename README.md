# MiniGPT — Decoder-Only Transformer from Scratch

A lightweight GPT-style language model built from scratch in **PyTorch**, featuring causal multi-head self-attention, pre-LayerNorm transformer blocks, weight tying, and **BPE tokenization** via `tiktoken`.

## Architecture

- **Model Type:** Decoder-only Transformer (GPT-style)
- **Tokenizer:** Byte Pair Encoding (`tiktoken` — `gpt2`, 50,257 vocab)
- **Context Length (`block_size`):** 128 tokens
- **Embedding Dimension (`n_embd`):** 128
- **Attention Heads (`n_head`):** 4
- **Transformer Layers (`n_layer`):** 4
- **Weight Tying:** Shared weights between token embeddings and output projection (`lm_head`)

## Project Structure

```text
mini-GPT/
├── model.py          # Transformer blocks, causal self-attention, MiniGPT class
├── train.py          # Dataset loading, BPE tokenization, and training loop
├── generate.py       # Checkpoint loading and autoregressive text generation
├── requirements.txt  # Python dependencies
└── .gitignore        # Excludes venv, datasets, and .pt checkpoints


# Setup
##Clone the repository: 

git clone [https://github.com/Aditya-Raj26/mini-GPT.git](https://github.com/Aditya-Raj26/mini-GPT.git)
cd mini-GPT

Create and activate a virtual environment:

python3 -m venv venv

source venv/bin/activate        # macOS / Linux
# .\venv\Scripts\Activate.ps1   # Windows PowerShell

Install dependencies:   

pip install -r requirements.txt

#Usage   
## Train the model   
## Downloads the Tiny Shakespeare dataset automatically (or uses your own input.txt) and saves checkpoint_bpe.pt:   

python3 train.py

## Generate text   
## Pass a starting prompt via the command line:   

python3 generate.py "ROMEO:"

# Training on Custom Data

Replace input.txt with any plain-text UTF-8 file and adjust the hyperparameters at the top of train.py (N_EMBD, N_LAYER, DROPOUT, MAX_ITERS) based on your dataset size.