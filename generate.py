import sys
import torch
from model import MiniGPT

CHECKPOINT_FILE = "checkpoint.pt"
device = "cuda" if torch.cuda.is_available() else "cpu"

checkpoint = torch.load(CHECKPOINT_FILE, map_location=device, weights_only=False)
config = checkpoint["config"]
stoi = checkpoint["stoi"]
itos = checkpoint["itos"]

model = MiniGPT(**config).to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

encode = lambda s: [stoi[c] for c in s if c in stoi]
decode = lambda l: "".join([itos[i] for i in l])

prompt = sys.argv[1] if len(sys.argv) > 1 else input("Enter prompt: ")
encoded_prompt = encode(prompt) or [0]

context = torch.tensor([encoded_prompt], dtype=torch.long, device=device)
output_ids = model.generate(context, max_new_tokens=300, temperature=0.8)[0].tolist()

print("\n--- Generated Text ---\n")
print(decode(output_ids))