import os
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
from model import GPT, GPTConfig

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer_path = os.path.join(BASE_DIR, "tokenizer.json")
ckpt_path = os.path.join(BASE_DIR, "fr_to_tifinagh.pt")

if not os.path.exists(tokenizer_path) or not os.path.exists(ckpt_path):
    raise FileNotFoundError("Missing tokenizer.json or fr_to_tifinagh.pt. Run prepare.py and train.py first.")

tokenizer = Tokenizer.from_file(tokenizer_path)
eot_id = tokenizer.token_to_id("<|endoftext|>")
assert eot_id is not None, "<|endoftext|> missing from tokenizer"

config = GPTConfig(
    block_size=64,
    vocab_size=4096,
    n_layer=4,
    n_head=4,
    n_embd=256,
    dropout=0.0,
    bias=False,
)
model = GPT(config).to(DEVICE)
model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
model.eval()


@torch.no_grad()
def translate_fr_to_tifinagh(
    french_text: str, max_new_tokens: int = 32, temperature: float = 0.0
) -> str:
    prompt = f"FR: {french_text.strip()} -> TIF:"
    encoded = tokenizer.encode(prompt).ids
    idx = torch.tensor([encoded], dtype=torch.long, device=DEVICE)

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -config.block_size:]
        logits, _ = model(idx_cond)
        next_logits = logits[:, -1, :]

        if temperature <= 0.0:
            next_id = torch.argmax(next_logits, dim=-1, keepdim=True)
        else:
            probs = F.softmax(next_logits / temperature, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)

        if next_id.item() == eot_id:
            break
        idx = torch.cat((idx, next_id), dim=1)

    decoded = tokenizer.decode(idx[0].tolist())
    return decoded.split("-> TIF:")[-1].strip()


if __name__ == "__main__":
    print("\n=== French -> Tifinagh Amazigh LLM Translator ===")
    print("Type a French word or phrase and press Enter (or 'q' to quit).\n")

    while True:
        text = input("FR > ").strip()
        if text.lower() in {"q", "quit", "exit"}:
            break
        if not text:
            continue
        tifinagh = translate_fr_to_tifinagh(text)
        print(f"TIF > {tifinagh}\n")