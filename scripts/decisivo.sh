#!/usr/bin/env bash
# Campaña del experimento decisivo (Linux / macOS / WSL). Desde la raíz del paquete:
#   bash scripts/decisivo.sh            # todo, en orden
#   bash scripts/decisivo.sh D2         # sólo las configuraciones que empiezan por D2
# Cada experimento guarda en results/<nombre>/ y se puede reanudar si se interrumpe.
set -e
cd "$(dirname "$0")/.."
FILTRO="${1:-D}"
python scripts/experimento.py configs/D1_constructores.json --prueba     # comprobación rápida (~1 min)
for f in configs/${FILTRO}*.json; do
  python scripts/experimento.py "$f" --reanudar 2>&1 | tee "results/$(basename "$f" .json).log"
done
