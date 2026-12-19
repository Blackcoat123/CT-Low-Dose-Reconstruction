#!/bin/bash
# Package the evaluation archives for public release (Hugging Face / Zenodo).
#
# One tar.gz per (archive, anatomy) plus a sha256 manifest, written to
# $OUT (default: a `release` folder next to the archives on scratch).  The
# 474 GB training ladder is NOT packaged: it is regenerable from two columns per
# slice with simulation_code/make_corrected_archive.py (see DATASET.md).
#
#   ./package_release_archives.sh                 # packages the five evaluation archives
#   ARCHIVES="LDCT_Test_HeldOut_matched" ./package_release_archives.sh
#
# Upload afterwards (needs a Hugging Face token with write access):
#   pip install -U huggingface_hub
#   hf auth login            # or: export HF_TOKEN=hf_...
#   hf upload-large-folder <user>/dose-flow-ct-archives $OUT --repo-type dataset
set -euo pipefail
ROOT=${ROOT:-/bhallukah/d22001/Dose-Flow}
OUT=${OUT:-$ROOT/release}
ARCHIVES=${ARCHIVES:-"LDCT_Test_HeldOut_matched LDCT_Test_HeldOut_independent LDCT_Test_HeldOut_offgrid_matched LDCT_Test_Grid_matched LDCT_Probe_Train_matched"}
mkdir -p "$OUT"
cp "$(dirname "$0")/../DATASET.md" "$OUT/README.md"
: > "$OUT/sha256sums.txt"
for A in $ARCHIVES; do
  for ANAT in abdomen lungs; do
    [ -d "$ROOT/$A/$ANAT" ] || continue
    T="$OUT/${A}__${ANAT}.tar.gz"
    echo "packing $T"
    tar -C "$ROOT" -czf "$T" "$A/$ANAT"
    (cd "$OUT" && sha256sum "$(basename "$T")" >> sha256sums.txt)
  done
done
du -sh "$OUT"; cat "$OUT/sha256sums.txt"
