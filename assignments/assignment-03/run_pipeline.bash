#!/usr/bin/env bash
# Run the curation pipeline for one domain, optionally starting from a later stage.
#   bash run_pipeline.bash flowers                # all stages
#   bash run_pipeline.bash landscapes clip_filter # resume from the CLIP stage
# Stages: collect download dedup clip_filter caption caption_check export
# Environment: T2I_DATA (data root, default ./data), T2I_CONTACT (URL/e-mail sent in the User-Agent),
#              CAPTION_MODEL (default Qwen/Qwen3-VL-2B-Instruct), GPU_MEM_FRAC (0 = no cap).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
DOMAIN=${1:?usage: run_pipeline.bash <landscapes|flowers> [first_stage]}
FROM=${2:-collect}
PY=${PYTHON:-python}
STAGES=(collect download dedup clip_filter caption caption_check export)
CAPTION_MODEL=${CAPTION_MODEL:-Qwen/Qwen3-VL-2B-Instruct}
GPU_MEM_FRAC=${GPU_MEM_FRAC:-0}
started=0
for s in "${STAGES[@]}"; do
  [ "$s" = "$FROM" ] && started=1
  [ $started = 1 ] || continue
  echo "=== [$DOMAIN] $s  $(date '+%F %T')"
  case $s in
    clip_filter) $PY -m data_pipeline.clip_filter --domain "$DOMAIN" --gpu-mem-frac "$GPU_MEM_FRAC" ;;
    caption)     $PY -m data_pipeline.caption --domain "$DOMAIN" --model "$CAPTION_MODEL" --gpu-mem-frac "$GPU_MEM_FRAC" ;;
    *)           $PY -m data_pipeline.$s --domain "$DOMAIN" ;;
  esac
done
[ $started = 1 ] || { echo "unknown stage $FROM (choose from ${STAGES[*]})"; exit 1; }
echo "=== [$DOMAIN] done  $(date '+%F %T')"
