#!/usr/bin/env bash
# Download the HOMER+ household-routine dataset (public, MIT). Needs internet. About 7.4 GB on disk.
#   bash scripts/get_data.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/tonight.env

RAW="${HB_RAW:-$HB_DATA/raw/HOMER_PLUS}"
COMMIT="7b368b3bf77f74071793580d2cab6c831592ccf2"

if [ -d "$RAW/HouseholdA/routines_train" ]; then
  echo "HOMER+ already present at $RAW"
else
  mkdir -p "$(dirname "$RAW")"
  git clone https://github.com/Maithili/HOMER_PLUS.git "$RAW"
fi
git -C "$RAW" checkout -q "$COMMIT" 2>/dev/null || echo "WARNING: could not check out the pinned commit $COMMIT; using what was cloned."

ok=1
for h in A B C; do
  ntrain=$(ls "$RAW/Household$h/routines_train" 2>/dev/null | wc -l | tr -d ' ')
  ntest=$(ls "$RAW/Household$h/routines_test" 2>/dev/null | wc -l | tr -d ' ')
  echo "Household $h: $ntrain train days, $ntest test days"
  if [ "$ntrain" != "65" ] || [ "$ntest" != "10" ]; then ok=0; fi
done
du -sh "$RAW" | sed 's/^/size: /'
if [ "$ok" = "1" ]; then
  echo "DATA OK"
else
  echo "DATA INCOMPLETE: expected 65 train and 10 test days per household"
  exit 1
fi
