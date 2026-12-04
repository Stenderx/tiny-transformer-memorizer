#!/usr/bin/env bash
# Scarica enwik8 (benchmark ufficiale) e compila cmix dal sorgente.
# Poi crea le fette enwik5 (100 KB), enwik6 (1 MB), enwik7 (10 MB).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p downloads/enwik8 data

if [ ! -f data/enwik8 ]; then
  curl -fsSL -o downloads/enwik8/enwik8.zip https://mattmahoney.net/dc/enwik8.zip
  unzip -o -q downloads/enwik8/enwik8.zip -d data
fi
echo "2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8  data/enwik8" | shasum -a 256 -c

if [ ! -x downloads/cmix-src/cmix ]; then
  [ -d downloads/cmix-src ] || git clone --depth 1 https://github.com/byronknoll/cmix.git downloads/cmix-src
  # "make all" aggiunge -Ofast -march=native; "make cmix" da solo compila senza ottimizzazioni
  make -C downloads/cmix-src all CXX="${CXX:-clang++}"
fi

for n in 5 6 7; do head -c $((10**n)) data/enwik8 > "data/enwik$n"; done
ls -l data
