#!/usr/bin/env bash
# The time of a query for each size of the blocked scorer's block, from 2^9 to 2^15 documents,
# twice over to show the noise. Run from the crate's root:
#
#     benches/block_sizes.sh
#
# TFIDF_BENCH_SIZES sets the corpus sizes (default 100000,1000000); TFIDF_BLOCK_RANGE the
# powers of two (default "9 10 11 12 13 14 15"). On Linux the runs are pinned to one core if
# taskset is there (TFIDF_BENCH_CORE, default 2).
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== machine"
if command -v lscpu >/dev/null; then
  lscpu | grep -E '^(Model name|Architecture|CPU\(s\)|Thread\(s\) per core|L1d|L2|L3)' || true
elif command -v sysctl >/dev/null; then
  sysctl -n machdep.cpu.brand_string 2>/dev/null || true
  sysctl hw.l1dcachesize hw.l2cachesize hw.perflevel0.l1dcachesize hw.perflevel0.l2cachesize 2>/dev/null || true
fi
rustc --version
echo

pin=()
if command -v taskset >/dev/null; then pin=(taskset -c "${TFIDF_BENCH_CORE:-2}"); fi

bits_list=(${TFIDF_BLOCK_RANGE:-9 10 11 12 13 14 15})
for bits in "${bits_list[@]}"; do
  echo "building with blocks of 2^$bits ..." >&2
  if ! TFIDF_BLOCK_BITS=$bits cargo bench --bench block_sizes --no-run -q; then
    echo "the build with blocks of 2^$bits failed" >&2
    exit 1
  fi
  bin=$(TFIDF_BLOCK_BITS=$bits cargo bench --bench block_sizes --no-run --message-format=json 2>/dev/null \
    | grep -o '"executable":"[^"]*block_sizes[^"]*"' | tail -1 | cut -d'"' -f4)
  if [ -z "$bin" ]; then
    echo "no block_sizes executable found for 2^$bits" >&2
    exit 1
  fi
  cp "$bin" "target/block_sizes_$bits"
done

echo "== microseconds per query (best of 7), two rounds"
for round in 1 2; do
  for bits in "${bits_list[@]}"; do
    ${pin[@]+"${pin[@]}"} "target/block_sizes_$bits"
  done
  echo
done
