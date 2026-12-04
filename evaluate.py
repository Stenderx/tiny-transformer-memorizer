"""Verifica la memorizzazione con due test indipendenti.

1. Teacher forcing: per ogni posizione il modello vede il prefisso vero e
   deve predire il token successivo -> accuracy per token.
2. Generazione libera: partendo solo da <BOS>, il modello genera N token
   usando le proprie predizioni -> il testo deve coincidere carattere per carattere.

Uso:
    uv run evaluate.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from memorizer import CharTokenizer, ModelConfig, TinyTransformer
from train import load_tokens, pick_device


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, default=Path("checkpoints/memorizer.pt"))
    p.add_argument("--text", type=Path, default=Path("data/testo.txt"))
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    device = pick_device(args.device)
    ckpt = torch.load(args.ckpt, map_location=device)
    cfg = ModelConfig(**ckpt["config"])
    tok = CharTokenizer.from_state_dict(ckpt["tokenizer"])
    model = TinyTransformer(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    _, _, text = load_tokens(args.text, cfg.block_size)
    ids = tok.encode(text)
    n = len(ids)

    # 1) Teacher forcing
    x = torch.tensor([[tok.bos_id] + ids[:-1]], device=device)
    y = torch.tensor([ids], device=device)
    with torch.no_grad():
        pred = model(x).argmax(-1)
    correct = (pred == y).sum().item()
    print(f"[teacher forcing] accuracy: {correct}/{n} = {correct / n:.2%}")

    # 2) Generazione autoregressiva da <BOS>
    out = model.generate(torch.tensor([[tok.bos_id]], device=device), n_new=n)
    generated = tok.decode(out[0].tolist())
    match = sum(a == b for a, b in zip(generated, text))
    print(f"[generazione]     caratteri identici: {match}/{n} = {match / n:.2%}")
    print(f"[generazione]     testo identico: {generated == text}")

    if generated != text:
        first = next(i for i, (a, b) in enumerate(zip(generated, text)) if a != b)
        print(f"Prima differenza alla posizione {first}: atteso {text[first]!r}, generato {generated[first]!r}")
    else:
        print("\n--- Inizio del testo rigenerato ---")
        print(generated[:300] + "...")


if __name__ == "__main__":
    main()
