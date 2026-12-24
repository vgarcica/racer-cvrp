#!/usr/bin/env bash
# Descarga FILO2 (commit fijado), le añade el arranque desde una solución dada y lo compila en _filo2/filo2.
# No toca ninguna otra instalación de FILO2. Requisitos: git, cmake >= 3.22, g++ >= 9, make, patch.
#   bash scripts/filo2/compilar_filo2.sh
# FILO2 es GPL-3.0 (https://github.com/acco93/filo2); el parche se distribuye con la misma licencia.
set -euo pipefail
AQUI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RAIZ="$(cd "$AQUI/../.." && pwd)"
SRC="$RAIZ/_filo2/src"
COMMIT=17b8f844b4779832d673b59d6ba28aedee1cba52
mkdir -p "$RAIZ/_filo2"
if [ ! -d "$SRC/.git" ]; then
  git init -q "$SRC"
  git -C "$SRC" remote add origin https://github.com/acco93/filo2.git
fi
git -C "$SRC" sparse-checkout set --no-cone '/*' '!/results/' '!/instances/' '!/imgs/'
git -C "$SRC" fetch -q --depth 1 --filter=blob:none origin "$COMMIT"
git -C "$SRC" checkout -q --force FETCH_HEAD
cp "$AQUI/inicial.hpp" "$SRC/solution/inicial.hpp"
patch -s -d "$SRC" -p1 < "$AQUI/arranque.patch"
cmake -S "$SRC" -B "$SRC/build" -DCMAKE_BUILD_TYPE=Release -DENABLE_VERBOSE=ON -DENABLE_TIMELIMIT=ON >/dev/null
cmake --build "$SRC/build" -j "$(nproc)" >/dev/null 2>&1 || { echo "Error al compilar FILO2"; exit 1; }
cp "$SRC/build/filo2" "$RAIZ/_filo2/filo2"
echo "Listo: $RAIZ/_filo2/filo2"
