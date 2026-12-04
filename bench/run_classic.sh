#!/usr/bin/env bash
# Comprime le fette di enwik8 con i compressori classici e scrive results_classic.csv
set -euo pipefail
cd "$(dirname "$0")"
echo "file,size,gzip9,bzip2_9,xz9e,zstd19,brotli11" > results_classic.csv
for f in enwik5 enwik6 enwik7 enwik8; do
  p="data/$f"
  echo "$f,$(stat -f%z "$p"),$(gzip -9c "$p"|wc -c|tr -d ' '),$(bzip2 -9c "$p"|wc -c|tr -d ' '),$(xz -9e -T1 -c "$p"|wc -c|tr -d ' '),$(zstd -19 --long=27 -q -c "$p"|wc -c|tr -d ' '),$(brotli -q 11 -w 24 -c "$p"|wc -c|tr -d ' ')"
done | tee -a results_classic.csv
