#!/bin/bash
#SBATCH --job-name=diamond_kmunet
#SBATCH --output=/blue/iruchkin/khek.do/diamond_pixel_results/logs/kmunet_cv_%A_%a.out
#SBATCH --error=/blue/iruchkin/khek.do/diamond_pixel_results/logs/kmunet_cv_%A_%a.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=khek.do@ufl.edu
# KineMamba-shaped U-Net (see CLAUDE.md), pixel MAE + TTC MAE trained jointly. Pixel weight 0.5 puts DIAMOND's [-1, 1] pixel MAE
# on KineMamba's [-0.5, 0.5] scale, matching his weights 1 and 1
# (--loss-b 1 --loss-c 1), single-step teacher-forced training (--autoregressive-steps 0) as in KineMamba.
# Fold 0 only; --array=0-4 for the full CV.
# Timing run first: sbatch --export=ALL,EPOCHS=1 <this script> (writes to a separate _timing_e1 directory).
# Resume an existing run: sbatch --export=ALL,RESUME=1 <this script>
# Other model sizes: sbatch --export=ALL,DENSE=<width> <this script>, widths from scripts/size_sweep.py
#   (writes to <run>_d<width>; the default 1024 is 55.09M)
# Stops after 5 epochs without a new best.pt; change with PATIENCE=<n>, PATIENCE=0 trains every epoch.
# Pixels-only ablation (same teacher forcing, no TTC): sbatch --export=ALL,TTC=0 <this script>
#   writes to cv_kinemamba_unet_ar0_gain40
#SBATCH --array=0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00

set -euo pipefail

# Before submitting: mkdir -p /blue/iruchkin/khek.do/diamond_pixel_results/logs
# Edit these paths to match your HiPerGator checkout and virtual environment.
cd /home/khek.do/diamond-pixel-cv
module purge
module load python/3.11
module load cuda/12.1.1
source /home/khek.do/diamond/.venv/bin/activate

# DATASET=exact or DATASET=path trains on the 2000-episode regenerated data with that continuous TTC label
# (ttc_exact: frozen motion; ttc_path: lane-following paths). Unset: the original data and its obs_ttc label.
case "${DATASET:-}" in
    exact|path|exact_neg1|path_neg1)  # _neg1: the same episodes with no collision stored as -1 instead of 21
        # The raw folder is flat; *_split holds symlinks with episodes 1-1800 in train/ and 1801-2000 in test/.
        SOURCE=/blue/iruchkin/khek.do/data/dataset_eps_2000_200steps_ttc_${DATASET}_split
        PREPARED=/blue/iruchkin/khek.do/data/diamond_dataset_2000_200steps_ttc_${DATASET}_kfold_full
        TTC_COLUMN=ttc_${DATASET%_neg1} ;;
    "")
        SOURCE=/blue/iruchkin/khek.do/data/dataset_episodes_1000_200steps
        PREPARED=/blue/iruchkin/khek.do/data/diamond_dataset_1000_200steps_kfold_full
        TTC_COLUMN=obs_ttc ;;
    *) echo "DATASET must be exact, path, exact_neg1, path_neg1 or unset" >&2; exit 1 ;;
esac

python -u scripts/prepare_pixel_data.py \
    --source "$SOURCE" \
    --output "$PREPARED" \
    --seed 0 \
    --no-crop \
    --ttc-column "$TTC_COLUMN" $([[ "${DATASET:-}" == *_neg1 ]] && echo --check-neg1)

# Python reads the fold index from Slurm automatically and aggregates completed folds.
# To resume, add --resume to this command and keep the same --output directory.
# For a new experiment, change --output instead.
python -u scripts/cross_validate_pixels.py \
    --data "$PREPARED" \
    --output /blue/iruchkin/khek.do/diamond_pixel_results/$([ "${TTC:-1.0}" = 0 ] && echo cv_kinemamba_unet_ar0_gain40 || echo cv_kinemamba_unet_ttc_pw05_gain40)${DATASET:+_$DATASET}${DENSE:+_d$DENSE}${EPOCHS:+_timing_e$EPOCHS} \
    --epochs ${EPOCHS:-25} \
    --early-stop-patience ${PATIENCE:-5} \
    --workers 8 \
    --pixel-mask-gain 40 \
    --pixel-mae-weight 0.5 \
    --diffusion-mse-weight 0 \
    --ttc-loss-weight ${TTC:-1.0} \
    --batch-size 32 \
    --dense-bottleneck-dim ${DENSE:-1024} \
    --kinemamba-unet \
    --autoregressive-steps 0 ${RESUME:+--resume}
