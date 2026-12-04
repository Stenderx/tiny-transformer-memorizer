# tiny-transformer-memorizer

Un piccolo Transformer decoder-only (stile GPT, ~658k parametri) addestrato a
memorizzare **perfettamente** un testo di 2000 token: accuracy 100% sulla
predizione del token successivo e rigenerazione identica del testo partendo dal
solo token `<BOS>`.

## Avvio rapido

```bash
uv sync
uv run train.py      # addestra fino al 100% (pochi secondi su Apple Silicon)
uv run evaluate.py   # verifica accuracy e rigenerazione del testo
```

Con un altro testo: `uv run train.py --text mio.txt --n-tokens 2000`
(poi `uv run evaluate.py --text mio.txt`).

## Scelte di progetto

| Scelta | Perché |
|---|---|
| Tokenizer a caratteri (+ `<BOS>`) | Lossless, nessuna dipendenza; 2000 token = 2000 caratteri |
| `<BOS>` in testa all'input | Tutti i 2000 token sono target, anche il primo |
| Contesto = intero testo (`block_size=2000`) | Ogni posizione vede tutto il prefisso: la mappa prefisso → token è sempre univoca, quindi il 100% è raggiungibile in teoria |
| Embedding posizionali appresi | Il modello può "ricordare" il carattere per posizione |
| Niente dropout né weight decay | L'obiettivo è overfitting totale, non generalizzazione |
| Full batch (una sola sequenza) | Gradiente esatto, convergenza in ~50 step |
| Early stop dopo 20 step al 100% | Evita di fermarsi su un 100% instabile |

## Struttura

```
memorizer/tokenizer.py   tokenizer a caratteri
memorizer/model.py       Transformer (attention causale, MLP, LayerNorm pre-norm)
train.py                 training con warmup + cosine LR e early stop
evaluate.py              teacher forcing + generazione greedy da <BOS>
data/testo.txt           testo d'esempio (originale, 2133 caratteri)
```

## La rete più piccola

`uv run search_min.py` usa la codifica posizionale sinusoidale (0 parametri) e
cerca il `d_model` minimo per diverse architetture, verificando il 100% anche
dopo quantizzazione float16/int8. Risultati in `results/search.csv`.

| Rete | Parametri | Byte pesi | Testo / rete |
|---|---:|---:|---:|
| Default (learned pos, d=128, fp32) | 658.304 | 2.633.216 | 0,00076 |
| Minima: 1 layer, d=16, fp16 | 4.000 | 8.000 (+46 vocab) | 0,25 |
| gzip -9 | – | 1.065 | 1,89 |

Verifica: `uv run evaluate.py --ckpt checkpoints/smallest.pt --device cpu`

## Benchmark su Wikipedia

In [`bench/`](bench/) c'è il confronto tra compressori classici (gzip, bzip2, xz, zstd,
brotli) e cmix, uno dei migliori compressori basati su modelli predittivi, su fette di enwik8.

## Risultato di riferimento

```
step    45  loss 0.05432  acc 100.00%  (2000/2000)
[teacher forcing] accuracy: 2000/2000 = 100.00%
[generazione]     testo identico: True
```
