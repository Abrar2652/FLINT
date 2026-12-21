#!/usr/bin/env bash
# Fetch the public datasets and the GRAMS+ result artifact into data/raw and data/external.
# Run from the repository root. Needs git, curl and unzip.
set -euo pipefail
RAW=data/raw
EXT=data/external
mkdir -p "$RAW/zenodo" "$EXT"

# 250WT (semantic-model ground truth, read with the sm library)
if [ ! -d "$RAW/sm-datasets" ]; then
  git clone https://github.com/binh-vu/sm-datasets.git "$RAW/sm-datasets"
  git -C "$RAW/sm-datasets" checkout 150b9ab44ceeb31a57d0676c3161bb581b4ea211
fi

# SemTab sets (Zenodo): HardTables 2022 R1, WikidataTables 2023 R1, ToughTables (2T_WD), tFood
fetch() {  # fetch <record id> <remote file name> [local file name]
  local name=${3:-$2}
  local out="$RAW/zenodo/$name"
  [ -f "$out" ] || curl -L --fail -o "$out" "https://zenodo.org/records/$1/files/$2?download=1"
  local dir="$RAW/zenodo/${name%.zip}"
  [ -d "$dir" ] || unzip -q "$out" -d "$dir"
}
fetch 7416036 HardTablesR1.zip
fetch 8393535 WikidataTables2023R1.zip
fetch 4246370 2T_WD.zip
fetch 10048187 tfood_wiith_test_gt.zip tfood.zip   # md5 3688986e92918624c11712cce10c3df2

# GRAMS+ released predictions (baseline comparison on 250WT); the data.h5 files are zipped inside
if [ ! -d "$EXT/iswc24-gp" ]; then
  git clone https://github.com/binh-vu/iswc24-gp.git "$EXT/iswc24-gp"
  git -C "$EXT/iswc24-gp" checkout 5847e92
fi
find "$EXT/iswc24-gp/experiments/overall-performance" -name "*.zip" -execdir unzip -n -q {} \;

echo "Done. Expected layout:"
echo "  $RAW/sm-datasets/sm_datasets/datasets/250wt"
echo "  $RAW/zenodo/{HardTablesR1,WikidataTables2023R1,2T_WD,tfood}"
echo "  $EXT/iswc24-gp/experiments/overall-performance/{our,mtab,dagobah}250wt/data.h5"
