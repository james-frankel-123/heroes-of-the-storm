#!/bin/bash
# p1site CPU env for pikl_search.py (same exports as mcq_jobs.sh). From anywhere:
#   bash paper1_revision/pikl_jobs.sh calib | queue 16 | pair A__B | score
set -euo pipefail
T=$(cd "$(dirname "$0")/.." && pwd)
cd "$T"
export P1_TIERS=site RERUN_NS=p1site RERUN_SPLIT=p1val RERUN_SLOW_GPU=-1 REPLAY_SNAPSHOT=1
export REPLAY_SNAPSHOT_PATH=$T/snapshots/replay_snapshot_2026-05-22_1956753_p1site.json
export WP_STATS_PATH=$T/paper1_revision/site/cache/stats/deploy.json
export P1R_COMP_PATH=$T/paper1_revision/site/cache/stats/deploy_compositions.json
export PYTHONPATH=$T/paper1_revision/oct2026_site WANDB_MODE=disabled PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 P1R_NPROC=${P1R_NPROC:-3}
exec python3 -u paper1_revision/pikl_search.py "$@"
