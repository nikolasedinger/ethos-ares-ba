#!/usr/bin/env bash
# Code Laptop -> HILBERT. Läuft auf dem LAPTOP, überträgt über den Storage-Server
# (nie über den Login-Knoten). Bricht bei uncommitteten Änderungen ab und
# schreibt den Commit-Hash nach COMMIT, damit jeder Lauf seinen Code-Stand kennt.
# Aufruf: hpc/deploy.sh [Zielordner unter /gpfs/project/<Unikennung>]   (Standard: ethos-ares)
#   hpc/deploy.sh ethos-hpo   fuer die HPO-Worker; so bleibt ethos-ares fuer laufende Jobs unberuehrt.
set -euo pipefail
ZIEL=${1:-ethos-ares}
case "$ZIEL" in ethos-ares|ethos-hpo) ;; *) echo "Unbekannter Zielordner: $ZIEL" >&2; exit 1 ;; esac
cd "$(git rev-parse --show-toplevel)"
# Unikennung aus HPC_USER oder einmalig lokal: git config hpc.user <Unikennung>
# (steht nur in .git/config und wird nicht mit gepusht).
HPC_USER=${HPC_USER:-$(git config --get hpc.user || true)}
: "${HPC_USER:?Unikennung fehlt: git config hpc.user <Unikennung> oder HPC_USER setzen}"
if [[ -n "$(git status --porcelain)" ]]; then
  echo "Abbruch: uncommittete Änderungen. Erst committen." >&2
  exit 1
fi
git rev-parse HEAD > COMMIT
rsync -av \
  --exclude data/ --exclude results/ --exclude '*.sif' \
  --exclude torchinductor_cache/ --exclude wandb/ --exclude '*.log' \
  ./ "$HPC_USER@storage.hpc.rz.uni-duesseldorf.de:/gpfs/project/$HPC_USER/$ZIEL/"
echo "Deployt nach $ZIEL: $(cat COMMIT)"
