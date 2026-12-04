"""Tokenizer a livello di carattere, senza perdita (decode(encode(x)) == x).

L'id 0 è riservato al token speciale <BOS> (inizio sequenza): il modello
riceve <BOS> come primo input e deve predire il primo carattere del testo,
così tutti i 2000 token del testo vengono predetti (nessuno è "regalato").
"""

from __future__ import annotations

BOS = "<BOS>"


class CharTokenizer:
    def __init__(self, chars: list[str]):
        self.itos = [BOS] + sorted(set(chars))
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        return cls(list(text))

    @property
    def bos_id(self) -> int:
        return 0

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[c] for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids if i != self.bos_id)

    def state_dict(self) -> dict:
        return {"itos": self.itos}

    @classmethod
    def from_state_dict(cls, state: dict) -> "CharTokenizer":
        tok = cls([])
        tok.itos = list(state["itos"])
        tok.stoi = {c: i for i, c in enumerate(tok.itos)}
        return tok
