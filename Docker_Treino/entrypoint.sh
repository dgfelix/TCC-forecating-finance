#!/bin/sh
set -e

cd /app/runner

# "python runner.py ..." passado direto no docker run tem prioridade
case "$1" in
  fila|laco|listar|"")
    exec python runner.py "${1:-${ACAO:-fila}}" --fila "${ARQUIVO_FILA:-/app/fila.yaml}"
    ;;
  *)
    exec "$@"
    ;;
esac
