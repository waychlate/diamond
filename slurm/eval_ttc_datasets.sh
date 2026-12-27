#!/bin/bash
# Score best.pt of the ttc_exact and ttc_path runs (slurm/launch_ttc_datasets.sh) on their fold 0 validation split:
# one-step pixels (pixel_eval_best), the 20-step rollout (rollout_best_h20) and the joint TTC head (ttc_eval_best).
# Three jobs per dataset, 6 h each (a 2000-episode fold has 400 validation episodes, twice the old 200). An output directory that already exists makes its job stop; delete it to rerun.
# Run from the checkout: bash slurm/eval_ttc_datasets.sh  (ONLY=pixels, ONLY=rollout or ONLY=ttc submits just that job per dataset)
set -euo pipefail
cd "$(dirname "$0")/.."
B=/blue/iruchkin/khek.do
for dataset in exact path; do
    R=$B/diamond_pixel_results/cv_kinemamba_unet_ttc_pw05_gain40_$dataset/fold_0
    DATA=$B/data/diamond_dataset_2000_200steps_ttc_${dataset}_kfold_full/folds/fold_0/test
    [ -z "${ONLY:-}" ] || [ "$ONLY" = pixels ] && \
    sbatch --job-name="eval_best_$dataset" --time=06:00:00 --export=ALL,R=$R,DATA=$DATA slurm/eval_best.sh
    [ -z "${ONLY:-}" ] || [ "$ONLY" = rollout ] && \
    sbatch --job-name="rollout_$dataset" --time=06:00:00 --export=ALL,R=$R,DATA=$DATA slurm/eval_rollout.sh
    [ -z "${ONLY:-}" ] || [ "$ONLY" = ttc ] && \
    sbatch --job-name="ttc_best_$dataset" --gres=gpu:1 --cpus-per-task=4 --mem=16gb --time=06:00:00 \
        --output=$B/diamond_pixel_results/logs/ttc_best_%j.out --error=$B/diamond_pixel_results/logs/ttc_best_%j.err \
        --wrap="cd $PWD && module purge && module load python/3.11 cuda/12.1.1 && source /home/khek.do/diamond/.venv/bin/activate && \
python -u scripts/evaluate_ttc.py --dataset $DATA --checkpoint $R/checkpoints/best.pt --config $R/config/trainer.yaml --output $R/ttc_eval_best"
    true
done
