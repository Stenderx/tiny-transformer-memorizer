"""Addestra un piccolo Transformer a memorizzare un testo di N token (default 2000).

Uso:
    uv run train.py                       # usa data/testo.txt, 2000 token
    uv run train.py --text mio.txt --n-tokens 2000
    uv run train.py --pos-encoding sinusoidal --d-model 32   # rete più piccola

Il training si ferma appena il modello predice correttamente (argmax) il 100%
dei token per alcuni step consecutivi, poi salva il checkpoint.
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from memorizer import CharTokenizer, ModelConfig, TinyTransformer


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_tokens(path: Path, n_tokens: int) -> tuple[CharTokenizer, list[int], str]:
    text = path.read_text(encoding="utf-8")
    if len(text) < n_tokens:
        raise SystemExit(f"Il testo ha solo {len(text)} token, ne servono {n_tokens}.")
    text = text[:n_tokens]
    tok = CharTokenizer.from_text(text)
    return tok, tok.encode(text), text


def make_batch(tok: CharTokenizer, ids: list[int], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    # Input = [BOS, t0, ..., t1998]  ->  Target = [t0, t1, ..., t1999]
    # Ogni token del testo è un target: N predizioni da indovinare tutte.
    x = torch.tensor([[tok.bos_id] + ids[:-1]], device=device)
    y = torch.tensor([ids], device=device)
    return x, y


@torch.no_grad()
def token_accuracy(model: TinyTransformer, x: torch.Tensor, y: torch.Tensor) -> tuple[float, int]:
    was_training = model.training
    model.eval()
    pred = model(x).argmax(dim=-1)
    model.train(was_training)
    correct = (pred == y).sum().item()
    return correct / y.numel(), correct


@dataclass
class TrainResult:
    model: TinyTransformer
    solved: bool       # 100% stabile raggiunto
    steps: int         # step eseguiti
    first_100: int     # primo step della serie finale al 100% (-1 se mai)
    accuracy: float
    seconds: float


def train_model(
    cfg: ModelConfig,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    lr: float = 3e-3,
    max_steps: int = 3000,
    warmup: int = 50,
    patience: int = 20,
    seed: int = 42,
    log_every: int = 0,
) -> TrainResult:
    torch.manual_seed(seed)
    model = TinyTransformer(cfg).to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0, betas=(0.9, 0.98))

    def lr_at(step: int) -> float:
        if step < warmup:
            return lr * (step + 1) / warmup
        progress = (step - warmup) / max(1, max_steps - warmup)
        return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

    streak, acc, t0, step = 0, 0.0, time.time(), 0
    for step in range(max_steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, cfg.vocab_size), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        acc, correct = token_accuracy(model, x, y)
        streak = streak + 1 if correct == y.numel() else 0
        if log_every and (step % log_every == 0 or streak == 1):
            print(f"step {step:5d}  loss {loss.item():.5f}  acc {acc:7.2%}  ({correct}/{y.numel()})")
        if streak >= patience:
            break
    solved = streak >= patience
    first = step - streak + 1 if streak else -1
    return TrainResult(model, solved, step + 1, first, acc, time.time() - t0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--text", type=Path, default=Path("data/testo.txt"))
    p.add_argument("--n-tokens", type=int, default=2000)
    p.add_argument("--n-layer", type=int, default=2)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--mlp-ratio", type=int, default=4)
    p.add_argument("--pos-encoding", choices=["learned", "sinusoidal"], default="learned")
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--patience", type=int, default=20, help="step consecutivi al 100%% prima di fermarsi")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, default=Path("checkpoints/memorizer.pt"))
    args = p.parse_args()

    device = pick_device(args.device)
    tok, ids, _ = load_tokens(args.text, args.n_tokens)
    x, y = make_batch(tok, ids, device)
    cfg = ModelConfig(
        vocab_size=tok.vocab_size,
        block_size=args.n_tokens,
        n_layer=args.n_layer,
        n_head=args.n_head,
        d_model=args.d_model,
        mlp_ratio=args.mlp_ratio,
        pos_encoding=args.pos_encoding,
    )
    n_params = TinyTransformer(cfg).num_params()
    print(f"device={device}  vocab={tok.vocab_size}  token={len(ids)}  parametri={n_params:,}")

    r = train_model(cfg, x, y, lr=args.lr, max_steps=args.max_steps, warmup=args.warmup,
                    patience=args.patience, seed=args.seed, log_every=25)
    if r.solved:
        print(f"\n100% di accuracy stabile dallo step {r.first_100} ({r.seconds:.1f}s).")
    else:
        print(f"\nAttenzione: max-steps raggiunto, accuracy finale {r.accuracy:.2%}.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": r.model.state_dict(), "config": cfg.to_dict(), "tokenizer": tok.state_dict()}, args.out)
    print(f"Checkpoint salvato in {args.out}")


if __name__ == "__main__":
    main()
