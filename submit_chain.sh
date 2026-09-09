#!/bin/bash
# Submit a chain of dependent training jobs to reach a step target beyond the
# 24h wall clock.
#
# Each link resumes from the newest checkpoint on disk (AUTO_RESUME=1) and is
# given the same absolute --train_num_steps, so the chain converges on the
# target and any link that finds it already met exits immediately.  Links are
# submitted with afterany rather than afterok because a job killed at the wall
# clock reports failure, which is the normal way a link ends here.
#
#   ./submit_chain.sh <NAME> <TOTAL_STEPS> <N_LINKS> [extra env assignments...]
set -euo pipefail
NAME=$1; TOTAL=$2; LINKS=$3; shift 3
DEP=""
for i in $(seq 1 "$LINKS"); do
    if [ -z "$DEP" ]; then
        JOB=$(NAME="$NAME" STEPS="$TOTAL" AUTO_RESUME=1 "$@" \
              sbatch --parsable --job-name="${NAME}_c${i}" run_train_v2.sh)
    else
        JOB=$(NAME="$NAME" STEPS="$TOTAL" AUTO_RESUME=1 "$@" \
              sbatch --parsable --dependency=afterany:"$DEP" \
              --job-name="${NAME}_c${i}" run_train_v2.sh)
    fi
    echo "  link $i: job $JOB${DEP:+ (after $DEP)}"
    DEP=$JOB
done
echo "chain for $NAME -> $TOTAL steps across $LINKS links"
