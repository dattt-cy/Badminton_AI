#!/usr/bin/env bash
# Retrain MATE (stage 1, ShuttleSet only) and its ablations, then HitNet and its ablations, one seed at a time.
# Finished runs are skipped and a stopped run continues from its last epoch, so the script can be rerun.
#   bash scripts/paper/run_backbone_retrain.sh mate 1
#   bash scripts/paper/run_backbone_retrain.sh hitnet 1
set -u
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8
kind=$1; seed=$2
cache="C:/Users/ADMIN/Downloads/AI_Classifier_cache"
logs=work_dirs/retrain/logs; mkdir -p "$logs"
for ablation in full no_motion no_se no_tcn no_attention; do
  name="${kind}_${ablation}_seed${seed}"; out="$cache/retrain/$name"
  [ -f "$out/finished" ] && { echo "[skip] $name"; continue; }
  echo "[start] $name $(date '+%F %T')"
  mkdir -p "$out"
  if [ "$kind" = mate ]; then
    python -u scripts/paper/train_rgb_scratch.py --ablation "$ablation" --seed "$seed" --workers 3 --output-dir "$out" >> "$logs/$name.log" 2>&1
  else
    python -u scripts/training/train_badminton_hitnet_v2.py --ablation "$ablation" --seed "$seed" --workers 3 \
      --manifest data/manifests/shuttleset_rgb.csv --window-cache "$cache/shuttleset_hit_full" --output-dir "$out" >> "$logs/$name.log" 2>&1
  fi
  status=$?
  [ $status -eq 0 ] || { echo "[failed] $name exit=$status"; exit $status; }
  touch "$out/finished"; echo "[finished] $name $(date '+%F %T')"
done
