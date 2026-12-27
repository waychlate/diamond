#!/bin/bash
#SBATCH --job-name=diamond_rollout
#SBATCH --output=/blue/iruchkin/khek.do/diamond_pixel_results/logs/rollout_%j.out
#SBATCH --error=/blue/iruchkin/khek.do/diamond_pixel_results/logs/rollout_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=khek.do@ufl.edu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00

# 20-step autoregressive rollout (scripts/evaluate_rollout.py) of a run's checkpoint on fold 0's test split.
# Defaults: the pixels-only KineMamba-shaped run, best.pt. Override with
# sbatch --export=ALL,R=<run>/fold_0,CKPT=state.pt,HORIZON=20 slurm/eval_rollout.sh
# The output directory must not exist yet; delete it to rerun.
set -euo pipefail

cd /home/khek.do/diamond-pixel-cv
module purge
module load python/3.11
module load cuda/12.1.1
source /home/khek.do/diamond/.venv/bin/activate

R=${R:-/blue/iruchkin/khek.do/diamond_pixel_results/cv_kinemamba_unet_gain40/fold_0}
DATA=${DATA:-/blue/iruchkin/khek.do/data/diamond_dataset_1000_200steps_kfold_full/folds/fold_0/test}
CKPT=${CKPT:-best.pt}
HORIZON=${HORIZON:-20}

python -u scripts/evaluate_rollout.py \
    --dataset "$DATA" \
    --checkpoint "$R/checkpoints/$CKPT" \
    --config "$R/config/trainer.yaml" \
    --horizon "$HORIZON" \
    --sigma-data 0.15 --seed 0 --order 1 --batch-size 32 --device cuda \
    --output "$R/rollout_${CKPT%.pt}_h$HORIZON"
