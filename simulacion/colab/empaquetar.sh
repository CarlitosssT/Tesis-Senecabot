#!/bin/bash
# Arma colab/senecabot_colab.tar.gz (~85 MB) con lo mínimo para entrenar y evaluar en Google Colab: el fork, el código
# de seneca_loco, la referencia, el agente inicial y la prueba de robustez. Incluye los cambios sin commit.
# Uso:  bash colab/empaquetar.sh [agente_inicial]      (p. ej. 2026-11-23/15-53-56, el de por defecto)
set -euo pipefail
cd "$(dirname "$0")/.."
AGENTE=${1:-2026-11-23/15-53-56}
REF=seneca_loco/data/processed_data/trajectory_adapted_rr_apar_0p70_df.npz
PKL=seneca_loco/artifacts/trained_agents_rr/$AGENTE/PPOJax_final.pkl
[ -f "$PKL" ] || { echo "No existe $PKL"; exit 1; }
SAL=colab/senecabot_colab.tar.gz
tar czf "$SAL" --transform 's,^,senecabot/,' \
  --exclude='__pycache__' --exclude='*.egg-info' --exclude='.pytest_cache' --exclude='LOCOMUJOCO_VARIABLES.yaml' \
  --exclude='LocoMuJoCo_recordings' --exclude='wandb' \
  loco-mujoco-seneca seneca_loco/simulation seneca_loco/pyproject.toml requirements.txt \
  analisis/robustez/robustez.py colab/trabajador.py colab/instalar_colab.sh "$REF" "$PKL"
ls -lh "$SAL"
