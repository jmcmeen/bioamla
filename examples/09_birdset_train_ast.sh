#!/usr/bin/env bash
#
# Workflow 9: train AST on a BirdSet subset
# -----------------------------------------
# BirdSet is a bird-sound benchmark built from Xeno-canto recordings. Each subset
# (HSN, NBP, UHH, ...) has a `train` split of focal recordings, one target species
# each, and `test_5s`, five-second clips cut from soundscape recordings at one site,
# each labelled with every species heard in it, or none.
#
# This script trains on HSN (High Sierra Nevada, 21 species) in two ways and then
# listens to soundscape clips:
#
#   1. single-label: one species per recording, evaluated on a held-out part of
#      `train` (the model is right about which bird a focal recording is of);
#   2. multi-label: evaluated on `test_5s`, BirdSet's own test, with its measure,
#      cmAP (the hard part: most clips hold no bird, some several);
#   3. predict on soundscape clips: every species above a threshold, or none;
#   4. score those predictions against the clips' own labels, per species.
#
# Needs: network for the first run (about 6 GB of Parquet for HSN, plus the base
# model) and a CUDA GPU. On an RTX 3060 (12 GB), with the subset already
# downloaded, the whole script took 16 minutes (one epoch each; 4 and 7 minutes
# of it training, the rest decoding and caching the audio).
#
# Data: `samuelstevens/BirdSet` is a Parquet copy of BirdSet on the Hugging Face
# Hub, one folder per subset. The official `DBD-research-group/BirdSet` repository
# needs a loading script that recent `datasets` releases no longer run.
#
# Licenses: every recording carries its own Creative Commons license (seven kinds
# in HSN's `train` split, several non-commercial or share-alike). They're in the
# `license` column; check them before you publish a dataset or model built on it.

set -euo pipefail

OUT=./out/09_birdset
DATA="$OUT/BirdSet"            # where the Parquet subset is downloaded
SUBSET=HSN                     # any BirdSet subset folder: HSN, NBP, POW, SSW, ...
EPOCHS=1
mkdir -p "$OUT"

# 1. Download one subset's Parquet files. `hf` comes with huggingface_hub (a
#    bioamla dependency): run this where bioamla is installed (an activated
#    environment, or `uv run` in a checkout). --include keeps it to that subset's
#    folder. A second run only checks the files, and finishes an interrupted one.
hf download samuelstevens/BirdSet --repo-type dataset \
  --include "$SUBSET/*" --local-dir "$DATA"
# (`--train-dataset samuelstevens/BirdSet:$SUBSET` also works without this step:
#  it downloads into the Hugging Face cache instead of a folder you can see.)

# 2. Single-label training on the focal recordings.
#    - ebird_code is each recording's one species.
#    - The recordings run for minutes, the model hears ten seconds: by default
#      the first ten. --event-column centres the window on a sound instead,
#      using BirdSet's detected_events ([start, end] seconds of each call):
#      a random event each time a recording is read for training, the first
#      one for evaluation.
#    - With no test split named, a stratified 20% of `train` is held out.
bioamla models ast train --train-dataset "$DATA/$SUBSET" --split train \
  --label-column ebird_code --event-column detected_events \
  --num-train-epochs "$EPOCHS" --fp16 --training-dir "$OUT/single" --report-to none

# 3. Multi-label training, evaluated on the soundscape clips.
#    - ebird_code_multilabel holds a list of species per row (empty: no bird),
#      so the model scores each species on its own (sigmoid) and the best
#      checkpoint is picked by cmAP, the macro average precision over the
#      species that occur in test_5s.
#    - --eval-split test_5s evaluates on BirdSet's test set instead of a slice
#      of train. That shows what to expect in the field, but don't tune
#      settings against it and then report it as a test score.
bioamla models ast train --train-dataset "$DATA/$SUBSET" --split train \
  --eval-split test_5s --label-column ebird_code_multilabel \
  --event-column detected_events \
  --num-train-epochs "$EPOCHS" --fp16 --training-dir "$OUT/multi" --report-to none

# 4. Listen to soundscape clips. Pull 200 test_5s clips as audio files; their
#    labels go to metadata.csv (`labels`: species joined with ";", empty for none).
#    This reads the Hub copy, so test_5s is downloaded again, into the datasets
#    cache (all of its files, even for 200 clips).
bioamla catalogs hf pull-dataset samuelstevens/BirdSet "$OUT/soundscape" \
  --config "$SUBSET" --split "test_5s[:200]" --label-column ebird_code_multilabel \
  --layout flat

#    The multi-label model reports every species scoring at least --threshold
#    (default 0.5), best first, or none; --top-k adds the three best scores
#    either way. Lower the threshold to find more birds, and more false alarms.
bioamla batch models predict --input-dir "$OUT/soundscape" \
  --model-path "$OUT/multi/best_model" --top-k 3 --output-dir "$OUT/predictions"

# 5. Score them against the clips' labels: cmAP, AUROC, F1 at the threshold, and
#    each species' average precision. The per-species table is where to look for
#    a species the model over-calls (high score, low precision) before you pick
#    a threshold for your own recordings.
bioamla models ast evaluate "$OUT/soundscape" --model-path "$OUT/multi/best_model" \
  --ground-truth "$OUT/soundscape/metadata.csv" --threshold 0.5 \
  --format json --output "$OUT/evaluation.json"

echo "Done. Models in $OUT/single/best_model and $OUT/multi/best_model;"
echo "predictions in $OUT/predictions, scores in $OUT/evaluation.json"

# What to expect (HSN, one epoch; a run on an RTX 3060):
# - Single-label: 89% accuracy on the held-out focal recordings.
# - Multi-label on all 12,000 test_5s clips: cmAP 0.23 (0.20 without
#   --event-column). Focal recordings are clean and close; soundscapes are quiet,
#   distant and mostly empty, so this is the number to improve (more epochs,
#   augmentation, more subsets), not the first one.
# - On the 200 clips of step 4: cmAP 0.37, AUROC 0.71 (fewer species occur in
#   them, so it isn't comparable with the full test set). After one epoch the
#   model scored mallard near 0.5 on most clips, birds or not: step 5 shows it as
#   a species predicted often with no clip holding it.
# - A single-label model names a species for every clip, birds or not; use the
#   multi-label one on soundscapes.
#
# Clean up: the downloaded subset ($DATA) and the datasets cache
# (`bioamla catalogs hf cache --datasets`, add `--purge -y` to free it).
