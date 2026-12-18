import sys
import torch
import tiktoken
from model import MiniGPT

CHECKPOINT_FILE = "checkpoint_bpe.pt"
device = "cuda" if torch.cuda.is_available() else "cpu"

checkpoint = torch.load(CHECKPOINT_FILE, map_location=device, weights_only=False)
config = checkpoint["config"]
enc = tiktoken.get_encoding(checkpoint["encoding_name"])

model = MiniGPT(**config).to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

prompt = sys.argv[1] if len(sys.argv) > 1 else input("Enter prompt: ")
encoded_prompt = enc.encode(prompt) or [enc.eot_token]

context = torch.tensor([encoded_prompt], dtype=torch.long, device=device)
output_ids = model.generate(context, max_new_tokens=150, temperature=0.8)[0].tolist()

print("\n--- Generated Text ---\n")
print(enc.decode(output_ids))