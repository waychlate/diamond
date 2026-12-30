#!/bin/bash
# Submit the joint pixel + TTC model on both regenerated datasets: ttc_exact (frozen motion) and ttc_path
# (lane-following paths). Fold 0, same settings as slurm/cross_validate_kinemamba_unet.sh: up to 25 epochs,
# stopping after 5 without a new best.pt. Each job prepares its own dataset first.
# Results: diamond_pixel_results/cv_kinemamba_unet_ttc_pw05_gain40_{exact,path}/fold_0
# Run from the checkout: bash slurm/launch_ttc_datasets.sh
set -euo pipefail
cd "$(dirname "$0")/.."
for dataset in ${DATASETS:-exact path}; do  # e.g. DATASETS=path_neg1 bash slurm/launch_ttc_datasets.sh
    # The raw folders are flat; preparation (like KineMamba's make_cv_folds.py) reads train/ and test/.
    # Episodes 1-1800 -> train/, 1801-2000 -> test/ as symlinks. Folds pool both in order, so this only names them.
    src=/blue/iruchkin/khek.do/data/dataset_eps_2000_200steps_ttc_$dataset
    dst=${src}_split
    if [ ! -d "$dst" ]; then
        compgen -G "$src/episode_*" >/dev/null || { echo "No episode_* files in $src" >&2; exit 1; }
        rm -rf "$dst.tmp"  # left over from an interrupted run
        mkdir -p "$dst.tmp/train" "$dst.tmp/test"
        for f in "$src"/episode_*; do
            n=$(basename "$f" | cut -d_ -f2)
            if [ $((10#$n)) -le 1800 ]; then ln -sr "$f" "$dst.tmp/train/"; else ln -sr "$f" "$dst.tmp/test/"; fi
        done
        mv "$dst.tmp" "$dst"
    fi
    echo "$dataset: $(ls "$dst/train" | wc -l) train, $(ls "$dst/test" | wc -l) test files"
    sbatch --job-name="diamond_ttc_$dataset" --export=ALL,DATASET=$dataset slurm/cross_validate_kinemamba_unet.sh
done
