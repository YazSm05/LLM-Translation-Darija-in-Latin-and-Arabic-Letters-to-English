import os
import json
import random
import urllib.request
import numpy as np
from tqdm import tqdm
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

DATA_URL = "https://huggingface.co/datasets/abdelhaqueidali/Tawalt-Amazigh-French-Dictionary/resolve/main/tawalt_fr.json"
VOCAB_SIZE = 4096
VAL_SPLIT_RATIO = 0.05
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_JSON = os.path.join(OUT_DIR, "tawalt_fr.json")

if __name__ == '__main__':
    # 1. Download JSON directly if not already cached locally
    if not os.path.exists(LOCAL_JSON):
        print("Downloading tawalt_fr.json...")
        urllib.request.urlretrieve(DATA_URL, LOCAL_JSON)

    with open(LOCAL_JSON, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    rows = raw_data["words"] if isinstance(raw_data, dict) and "words" in raw_data else raw_data

    # 2. Format valid French -> Tifinagh pairs
    pairs = []
    for row in rows:
        fr = (row.get("french") or "").strip()
        tif = (row.get("tifinagh") or "").strip()
        if fr and tif:
            pairs.append(f"FR: {fr} -> TIF: {tif}")

    print(f"Loaded {len(pairs):,} valid French -> Tifinagh pairs.")

    # 3. Train custom Byte-Level BPE tokenizer
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=["<|endoftext|>", "<|pad|>"]
    )
    tokenizer.train_from_iterator(pairs, trainer=trainer)

    tokenizer_path = os.path.join(OUT_DIR, "tokenizer.json")
    tokenizer.save(tokenizer_path)
    eot_id = tokenizer.token_to_id("<|endoftext|>")
    assert eot_id is not None, "<|endoftext|> token not found in tokenizer"
    print(f"Saved custom tokenizer ({VOCAB_SIZE} tokens) to {tokenizer_path}")

    # 4. Deterministic 95% / 5% train/val split
    random.seed(2357)
    random.shuffle(pairs)
    val_size = int(len(pairs) * VAL_SPLIT_RATIO)
    splits = {
        "val": pairs[:val_size],
        "train": pairs[val_size:],
    }

    # 5. Tokenize and write directly to train.bin and val.bin
    for split, texts in splits.items():
        all_ids = []
        for text in tqdm(texts, desc=f"Tokenizing {split}"):
            ids = tokenizer.encode(text).ids
            ids.append(eot_id)
            all_ids.extend(ids)

        filename = os.path.join(OUT_DIR, f"{split}.bin")
        arr = np.array(all_ids, dtype=np.uint16)
        arr.tofile(filename)
        print(f"Saved {filename}: {len(arr):,} tokens")