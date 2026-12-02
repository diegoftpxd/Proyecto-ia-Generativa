#!/bin/bash
# Genera pares de DPO con el propio Ministral 3 3B Reasoning, en una GPU de Slurm. Enviar desde la carpeta seleccion_arbol:
#   mkdir -p slurm/logs                     (una vez: Slurm no crea la carpeta de los logs)
#   sbatch generar_dpo.sbatch                                          300 pares en datos/dpo_ministral.jsonl
#   sbatch --qos=debug --time=0:30:00 generar_dpo.sbatch --salida datos/dpo_prueba.jsonl --pares 10 --problemas 4
# Los argumentos van a generar_dpo.py. Si el trabajo se corta, reenviarlo con la misma --salida retoma.
#SBATCH --job-name=dpo-datos
#SBATCH --comment="Proyecto IA Generativa: pares de DPO generados con Ministral 3 3B Reasoning y la recompensa de src/entorno.py"
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --partition=peteroa-default
#SBATCH --qos=regular
#SBATCH --gres=gpu:h100:1                # H100 HGX de 80 GB
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err
#SBATCH --time=6:00:00                   # se estiman 2 a 3 h; si se corta, reenviar y retoma

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

if ! command -v uv >/dev/null 2>&1; then
    echo "No se encontró uv. Instálalo con: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
    exit 1
fi

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/.cache/uv}"
export PYTHONUNBUFFERED=1  # El log de Slurm muestra el avance al momento

echo "Nodo: $(hostname)  Trabajo: ${SLURM_JOB_ID:-local}"
nvidia-smi -L

uv run generar_dpo.py "$@"
