#!/usr/bin/env bash
# ARCD (Mozannar et al., 2019; MIT licence, contexts from Arabic Wikipedia) and the machine-translated
# Arabic-SQuAD, both from the authors' SOQAL repository, pinned to a commit.
set -euo pipefail
COMMIT=${SOQAL_COMMIT:-1229d34aa2b7a0b9a2e4858c9268e68f45d7e3c4}
DEST="${1:-data/raw}"
mkdir -p "$DEST"
for f in arcd-train.json arcd-test.json Arabic-SQuAD.json; do
  [ -s "$DEST/$f" ] || curl -fsSL "https://raw.githubusercontent.com/husseinmozannar/SOQAL/$COMMIT/data/$f" -o "$DEST/$f"
done
ls -la "$DEST"
