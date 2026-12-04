#!/usr/bin/env bash
# Comprime e decomprime con cmix un file di data/, verifica che sia identico
# e salva tempi/memoria in out/<nome>.log.   Uso: ./run_cmix.sh enwik5 [enwik6 ...]
set -euo pipefail
cd "$(dirname "$0")"
CMIX=downloads/cmix-src/cmix
DICT=downloads/cmix-src/dictionary/english.dic
mkdir -p out
for name in "$@"; do
  log="out/$name.log"
  rm -f "out/$name.cmix" "out/$name.dec" out/"$name"*.temp
  { echo "== compress $name"; /usr/bin/time -l "$CMIX" -c "$DICT" "data/$name" "out/$name.cmix"; } >"$log" 2>&1
  { echo "== decompress $name"; /usr/bin/time -l "$CMIX" -d "$DICT" "out/$name.cmix" "out/$name.dec"; } >>"$log" 2>&1
  if cmp -s "data/$name" "out/$name.dec"; then echo "ROUNDTRIP_OK" >>"$log"; else echo "ROUNDTRIP_FAIL" >>"$log"; fi
  echo "$name: $(stat -f%z "out/$name.cmix") byte  $(tail -1 "$log")"
done
