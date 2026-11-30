#!/bin/bash -l
# X12 driver on CREATE (experiments/socialjax/cem_overseer.py; notes/formulation/x11_x12/deviations.md): a long
# CPU-only job that submits each generation of the cross-entropy search as a GPU array
# (~/ippo/ippo_overseer_array_main.sbatch), waits for it, reads each run's metrics.npz and updates the search,
# logging every generation to $STATE (JSON). It ends by submitting and waiting for the 27 validation runs.
#   mkdir -p /scratch/users/$USER/x12_cem/logs
#   sbatch --export=ALL,REPO=/scratch/users/$USER/socialjax_work/invasion-commons-x11,STATE=/scratch/users/$USER/x12_cem/cem_state.json \
#       experiments/socialjax/cem_driver.sbatch
# The cpu partition allows 2 days. In case the search takes longer, each driver first queues a successor that starts
# only if this job fails or runs out of time (afternotok) and resumes from $STATE; a driver that finishes cancels it.
# CHAIN caps the successors at 6, so a driver that keeps failing (a bug) does not resubmit itself for ever.
#SBATCH --job-name=x12_cem
#SBATCH --partition=cpu
#SBATCH --time=2-00:00:00
#SBATCH --mem=2G
#SBATCH --cpus-per-task=1
#SBATCH --output=/scratch/users/%u/x12_cem/logs/driver_%j.out
set -uo pipefail
WORK=/scratch/users/$USER/socialjax_work
CHAIN=${CHAIN:-0}
SCRIPT=$REPO/experiments/socialjax/cem_driver.sbatch
# sbatch from inside a job: drop this job's SLURM_*/SBATCH_* settings so they do not leak into the jobs it submits
CLEAN="env $(compgen -e | grep -E '^(SLURM|SBATCH)_' | sed 's/^/-u /' | tr '\n' ' ')"
NEXT=""
if [ "$CHAIN" -lt 6 ]; then
    NEXT=$($CLEAN sbatch --parsable --dependency=afternotok:$SLURM_JOB_ID \
        --export=ALL,REPO=$REPO,STATE=$STATE,CHAIN=$((CHAIN + 1)) "$SCRIPT")
    echo "$(date): successor $NEXT queued (starts only if job $SLURM_JOB_ID fails or times out)"
fi
module load python/3.11.6-gcc-13.2.0 2>/dev/null || echo "module python/3.11.6 not found; using the venv python"
source "$WORK/venv/bin/activate"
cd "$REPO"
export PYTHONPATH=$PWD
python -u -m experiments.socialjax.cem_overseer --state "$STATE" --repo "$REPO"
rc=$?
echo "$(date): driver exited with $rc"
if [ $rc -eq 0 ] && [ -n "$NEXT" ]; then scancel "$NEXT"; fi
exit $rc
