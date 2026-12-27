#!/bin/bash
# Parameter-size sweep: the joint pixel + TTC model on ttc_path, fold 0, at KineMamba's sizes. Only the dense
# bottleneck width changes (scripts/size_sweep.py fits the widths); compute per pass stays ~39 GMACs at every size.
#   75M -> 1664, 130M -> 3392, 170M -> 4672, 400M -> 11904   (55M is the existing width-1024 run)
# Results: diamond_pixel_results/cv_kinemamba_unet_ttc_pw05_gain40_path_d<width>/fold_0
# Run once, from the checkout, after slurm/launch_ttc_datasets.sh has built the _split folder:
#   bash slurm/launch_size_sweep.sh
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d /blue/iruchkin/khek.do/data/dataset_eps_2000_200steps_ttc_path_split ] || { echo "Run slurm/launch_ttc_datasets.sh first" >&2; exit 1; }
for width in 1664 3392 4672 11904; do
    sbatch --job-name="diamond_size_d$width" --export=ALL,DATASET=path,DENSE=$width slurm/cross_validate_kinemamba_unet.sh
done
