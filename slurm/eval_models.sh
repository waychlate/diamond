#!/bin/bash
#SBATCH --job-name=diamond_eval
#SBATCH --output=/blue/iruchkin/khek.do/diamond_pixel_results/logs/eval_models_%x_%j.out
#SBATCH --error=/blue/iruchkin/khek.do/diamond_pixel_results/logs/eval_models_%x_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=khek.do@ufl.edu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
# Evaluate best.pt of the size sweep and the -1 label run on fold 0's validation split. From the checkout:
#   bash slurm/eval_models.sh check    list each run's best epoch and what is already scored; submits nothing
#   bash slurm/eval_models.sh          one job per run, plus one job that times every size on the same GPU
# Then: python scripts/compare_models.py (see its --help)
# Each run gets pixel_eval_best, ttc_eval_best_rows and rollout_best_h20_rows. Finished ones are skipped, so submitting
# again only fills gaps. The _rows names keep the 55M run's older ttc_eval_best and rollout_best_h20, which lack the
# collision-only TTC scores.
set -euo pipefail

RESULTS=/blue/iruchkin/khek.do/diamond_pixel_results
DATA=/blue/iruchkin/khek.do/data
BASE=cv_kinemamba_unet_ttc_pw05_gain40_path
RUNS=${RUNS:-"$BASE ${BASE}_d1664 ${BASE}_d3392 ${BASE}_d4672 ${BASE}_d11904 ${BASE}_neg1"}
SPLIT=folds/fold_0/test

if [ -z "${MODE:-}" ]; then  # On the login node: check or submit
    cd "$(dirname "$0")/.."
    ready=""
    for run in $RUNS; do
        R=$RESULTS/$run/fold_0
        if [ ! -f "$R/checkpoints/best.pt" ]; then echo "MISSING best.pt: $run"; continue; fi
        ready="$ready $run"
        scored=""
        for out in pixel_eval_best ttc_eval_best_rows rollout_best_h20_rows; do
            [ -f "$R/$out/summary.json" ] && scored="$scored $out"
        done
        # The training job scores its last epoch after training, so ttc_eval/summary.json means it finished cleanly.
        echo "$run: $(cat "$R/checkpoints/best.json") finished=$([ -f "$R/ttc_eval/summary.json" ] && echo yes || echo NO) scored:${scored:- none}"
    done
    [ "${1:-}" = check ] && exit 0
    [ -n "$ready" ] || { echo "Nothing to submit" >&2; exit 1; }
    for run in $ready; do
        sbatch --job-name="eval_${run#cv_kinemamba_unet_ttc_pw05_gain40_}" --export=ALL,MODE=score,RUN=$run slurm/eval_models.sh
    done
    export RUNS="$ready"
    sbatch --job-name=model_cost --time=01:00:00 --export=ALL,MODE=cost slurm/eval_models.sh
    exit 0
fi

cd /home/khek.do/diamond-pixel-cv
module purge
module load python/3.11
module load cuda/12.1.1
source /home/khek.do/diamond/.venv/bin/activate

if [ "$MODE" = cost ]; then  # One job, so every size is timed on the same GPU
    for run in $RUNS; do
        R=$RESULTS/$run/fold_0
        python -u scripts/model_cost.py "$R/checkpoints/best.pt" --output "$R/model_cost_best.json"
    done
    exit 0
fi

R=$RESULTS/$RUN/fold_0
case "$RUN" in *_path_neg1*) label=path_neg1 ;; *_exact_neg1*) label=exact_neg1 ;; *_exact*) label=exact ;; *) label=path ;; esac
TEST=$DATA/diamond_dataset_2000_200steps_ttc_${label}_kfold_full/$SPLIT
COMMON=(--dataset "$TEST" --checkpoint "$R/checkpoints/best.pt" --config "$R/config/trainer.yaml")

# score <output name> <command...>: skip a finished evaluation, set an interrupted one aside.
score() {
    local out=$R/$1; shift
    if [ -f "$out/summary.json" ]; then echo "Already scored: $out"; return; fi
    if [ -e "$out" ]; then mv "$out" "$out.incomplete.$SLURM_JOB_ID"; fi
    python -u "$@" "${COMMON[@]}" --output "$out"
}
score ttc_eval_best_rows scripts/evaluate_ttc.py
score rollout_best_h20_rows scripts/evaluate_rollout.py --horizon 20 --sigma-data 0.15 --seed 0 --order 1 --batch-size 32 --device cuda
score pixel_eval_best scripts/evaluate_pixels.py --checkpoint-training-sigma 0.15 --sigma-data 0.15
