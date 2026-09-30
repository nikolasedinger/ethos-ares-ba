#!/usr/bin/env bash
# Code Laptop -> HILBERT. Läuft auf dem LAPTOP, überträgt über den Storage-Server
# (nie über den Login-Knoten). Bricht bei uncommitteten Änderungen ab und
# schreibt den Commit-Hash nach COMMIT, damit jeder Lauf seinen Code-Stand kennt.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
if [[ -n "$(git status --porcelain)" ]]; then
  echo "Abbruch: uncommittete Änderungen. Erst committen." >&2
  exit 1
fi
git rev-parse HEAD > COMMIT
rsync -av \
  --exclude data/ --exclude results/ --exclude '*.sif' \
  --exclude torchinductor_cache/ --exclude wandb/ --exclude '*.log' \
  ./ qaf43cud@storage.hpc.rz.uni-duesseldorf.de:/gpfs/project/qaf43cud/ethos-ares/
echo "Deployt: $(cat COMMIT)"
