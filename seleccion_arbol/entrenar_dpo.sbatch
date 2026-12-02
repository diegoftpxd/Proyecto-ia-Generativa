#!/bin/bash
# DPO de Ministral 3 3B Reasoning con los pares de datos/dpo.jsonl, en una GPU de Slurm. Enviar desde la carpeta seleccion_arbol:
#   mkdir -p slurm/logs                     (una vez: Slurm no crea la carpeta de los logs)
#   sbatch generar_dpo.sbatch                                          primero: genera datos/dpo_ministral.jsonl
#   sbatch entrenar_dpo.sbatch                                         DPO desde el modelo base (camino 5)
#   sbatch entrenar_dpo.sbatch --datos datos/dpo.jsonl --salida resultados/12_dpo_ministral_qwen   con los pares de Qwen
#   sbatch --qos=debug --time=0:30:00 entrenar_dpo.sbatch --salida resultados/dpo_prueba --max-pasos 2
# Los argumentos van a entrenar_dpo.py. Después, evaluar con:
#   sbatch evaluar_sft.sbatch --nombre "Ministral 3 3B DPO" --adaptador resultados/11_dpo_ministral/final
#SBATCH --job-name=dpo-ministral
#SBATCH --comment="Proyecto IA Generativa: DPO con LoRA de Ministral 3 3B Reasoning sobre datos/dpo.jsonl"
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --partition=peteroa-default
#SBATCH --qos=regular
#SBATCH --gres=gpu:h100:1                # H100 HGX de 80 GB
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err
#SBATCH --time=3:00:00                   # ~100 pasos con 300 pares; no retoma, así que se deja holgura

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

uv run entrenar_dpo.py "$@"
