#!/bin/bash
# Submit the joint pixel + TTC model on both regenerated datasets: ttc_exact (frozen motion) and ttc_path
# (lane-following paths). Fold 0, same settings as slurm/cross_validate_kinemamba_unet.sh: up to 25 epochs,
# stopping after 5 without a new best.pt. Each job prepares its own dataset first.
# Results: diamond_pixel_results/cv_kinemamba_unet_ttc_pw05_gain40_{exact,path}/fold_0
# Run from the checkout: bash slurm/launch_ttc_datasets.sh
set -euo pipefail
cd "$(dirname "$0")/.."
for dataset in exact path; do
    sbatch --job-name="diamond_ttc_$dataset" --export=ALL,DATASET=$dataset slurm/cross_validate_kinemamba_unet.sh
done
