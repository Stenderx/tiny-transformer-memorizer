"""Cerca la rete più piccola che memorizza il testo al 100% e ne misura i byte.

Per ogni famiglia di architetture (n_layer, mlp_ratio) prova d_model decrescenti
e si ferma alla prima che non raggiunge il 100%. Per i modelli riusciti verifica
anche se il 100% sopravvive alla quantizzazione dei pesi in float16 e in int8.

Uso:
    uv run search_min.py                 # griglia completa (~10-20 min su CPU)
    uv run search_min.py --quick         # griglia ridotta
"""

from __future__ import annotations

import argparse
import copy
import csv
import gzip
from pathlib import Path

import torch

from memorizer import ModelConfig, TinyTransformer
from train import load_tokens, make_batch, token_accuracy, train_model


def quantize_(model: TinyTransformer, mode: str) -> int:
    """Arrotonda i pesi in place come se fossero salvati in `mode`; ritorna i byte di storage."""
    total = 0
    with torch.no_grad():
        for p in model.parameters():
            if mode == "fp32":
                total += p.numel() * 4
            elif mode == "fp16":
                p.copy_(p.half().float())
                total += p.numel() * 2
            elif mode == "int8":
                # simmetrica per tensore: 1 byte per peso + 1 scala float32 per tensore
                scale = p.abs().max().clamp(min=1e-12) / 127
                p.copy_((p / scale).round().clamp(-127, 127) * scale)
                total += p.numel() + 4
    return total


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", type=Path, default=Path("data/testo.txt"))
    ap.add_argument("--n-tokens", type=int, default=2000)
    ap.add_argument("--max-steps", type=int, default=5000)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--device", default="cpu", help="per reti minuscole la CPU è più veloce della GPU")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("results/search.csv"))
    args = ap.parse_args()

    device = torch.device(args.device)
    tok, ids, text = load_tokens(args.text, args.n_tokens)
    x, y = make_batch(tok, ids, device)
    text_bytes = len(text.encode("utf-8"))
    gzip_bytes = len(gzip.compress(text.encode("utf-8"), 9))
    # Per ricostruire il testo serve anche il vocabolario (i 42 caratteri distinti).
    vocab_bytes = len("".join(tok.itos[1:]).encode("utf-8"))

    families = [(1, 4), (1, 2), (2, 2), (2, 1)] if not args.quick else [(1, 4), (2, 2)]
    d_values = [32, 28, 24, 20, 16, 12]
    rows, best = [], None

    print(f"testo: {text_bytes} B  |  gzip -9: {gzip_bytes} B  |  vocabolario: {vocab_bytes} B\n")
    print(f"{'layer':>5} {'mlp':>3} {'d':>3} {'param':>7} {'esito':>6} {'step':>5} "
          f"{'fp32':>6} {'fp16':>6} {'int8':>6}  byte minimi")

    for n_layer, mlp_ratio in families:
        for d in d_values:
            n_head = 2 if d % 2 == 0 else 1
            cfg = ModelConfig(vocab_size=tok.vocab_size, block_size=args.n_tokens, n_layer=n_layer,
                              n_head=n_head, d_model=d, mlp_ratio=mlp_ratio, pos_encoding="sinusoidal")
            r = train_model(cfg, x, y, lr=args.lr, max_steps=args.max_steps, warmup=50, patience=20)
            n_params = r.model.num_params()
            row = dict(n_layer=n_layer, mlp_ratio=mlp_ratio, d_model=d, n_head=n_head, params=n_params,
                       solved=r.solved, first_100=r.first_100, final_acc=round(r.accuracy, 4))

            ok = {}
            for mode in ("fp32", "fp16", "int8"):
                q = copy.deepcopy(r.model)
                nbytes = quantize_(q, mode)
                acc, _ = token_accuracy(q, x, y)
                ok[mode] = acc == 1.0
                row[f"{mode}_bytes"] = nbytes
                row[f"{mode}_acc"] = round(acc, 4)
            passing = [row[f"{m}_bytes"] for m in ("fp32", "fp16", "int8") if ok[m]]
            row["min_bytes"] = min(passing) if passing else None
            rows.append(row)

            mark = lambda m: f"{row[f'{m}_acc']:.2%}"[:6]
            print(f"{n_layer:>5} {mlp_ratio:>3} {d:>3} {n_params:>7,} {'OK' if r.solved else 'NO':>6} "
                  f"{r.steps:>5} {mark('fp32'):>6} {mark('fp16'):>6} {mark('int8'):>6}  "
                  f"{row['min_bytes'] if row['min_bytes'] else '-'}", flush=True)

            if row["min_bytes"] and (best is None or row["min_bytes"] < best[0]["min_bytes"]):
                best = (row, r.model, cfg)
            if not r.solved:
                break  # d più piccoli di questa famiglia falliranno ancora

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    if best is None:
        print("\nNessun modello ha raggiunto il 100%.")
        return
    row, model, cfg = best
    total = row["min_bytes"] + vocab_bytes
    print(f"\nRete più piccola al 100%: {row['n_layer']} layer, d_model={row['d_model']}, "
          f"mlp_ratio={row['mlp_ratio']}, {row['params']:,} parametri")
    print(f"  pesi: {row['min_bytes']:,} B  + vocabolario {vocab_bytes} B  = {total:,} B")
    print(f"  testo: {text_bytes:,} B  ->  rapporto testo/rete = {text_bytes / total:.3f}  "
          f"(gzip: {text_bytes / gzip_bytes:.3f})")

    ckpt = Path("checkpoints/smallest.pt")
    torch.save({"model": model.state_dict(), "config": cfg.to_dict(), "tokenizer": tok.state_dict()}, ckpt)
    print(f"  checkpoint fp32 in {ckpt}  |  risultati completi in {args.out}")


if __name__ == "__main__":
    main()
