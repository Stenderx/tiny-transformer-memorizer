# Benchmark: compressori classici vs cmix su enwik8

Confronto su fette di [enwik8](https://mattmahoney.net/dc/textdata.html) (primi 100 MB di
Wikipedia inglese) tra compressori classici e [cmix](https://github.com/byronknoll/cmix) v21,
compressore a context mixing con LSTM, tra i migliori del
[Large Text Compression Benchmark](https://mattmahoney.net/dc/text.html).

```bash
./setup.sh                    # scarica enwik8 (36 MB), verifica sha256, compila cmix
./run_classic.sh              # gzip, bzip2, xz, zstd, brotli -> results_classic.csv
./run_cmix.sh enwik5 enwik6   # cmix: comprime, decomprime, verifica (log in out/)
```

## Risultati (Apple M5, 24 GB RAM)

Byte compressi (in parentesi bit per carattere):

| File | Originale | gzip -9 | bzip2 -9 | xz -9e | zstd -19 | brotli 11 | cmix v21 |
|---|---:|---:|---:|---:|---:|---:|---:|
| enwik5 | 100.000 | 36.246 (2,90) | 31.372 (2,51) | 33.016 (2,64) | 33.744 (2,70) | 29.388 (2,35) | **19.742 (1,58)** |
| enwik6 | 1.000.000 | 355.798 (2,85) | 281.323 (2,25) | 290.732 (2,33) | 300.115 (2,40) | 281.012 (2,25) | _in corso_ |
| enwik7 | 10.000.000 | 3.688.465 (2,95) | 2.916.026 (2,33) | 2.720.256 (2,18) | 2.793.624 (2,23) | 2.704.839 (2,16) | – |
| enwik8 | 100.000.000 | 36.475.811 (2,92) | 29.008.758 (2,32) | 24.831.648 (1,99) | 26.395.074 (2,11) | 25.742.001 (2,06) | 14.623.723 (1,17)* |

\* valore pubblicato sul LTCB, non misurato qui: su questa macchina cmix procede a circa
0,5 KB/s con oltre 6 GB di RAM, quindi enwik8 richiederebbe giorni.

cmix v21 su enwik5: 209 s per comprimere, 196 s per decomprimere, picco 6,9 GB di RAM,
decompressione identica all'originale (verificata con `cmp`).

Nota: brotli parte avvantaggiato sulle fette piccole perché include un dizionario
statico di parole inglesi; cmix usa anch'esso un dizionario (`english.dic`).
