# Slurm jobs

Submit from the repository root. Before submitting the pixel jobs, run
`mkdir -p /blue/iruchkin/khek.do/diamond_pixel_results/logs` so Slurm can open their
log files on `/blue` rather than filling the home quota. Slurm opens these files
before executing the script, so creating this directory inside the job is too late.
Edit the literal paths directly in the two pixel jobs; no exports or shared setup
script are needed. The older data/TTC jobs still use the submission directory's
`logs/`; create that directory before submitting those jobs.

| File | Purpose |
| --- | --- |
| `eval_pixels.sh` | Existing-checkpoint masked/unmasked pixel MAE |
| `cross_validate_pixels.sh` | Five fresh DIAMOND runs with vehicle-weighted pixel MAE added to diffusion MSE, followed by pixel evaluation |
| `cross_validate_kinemamba_unet.sh` | KineMamba-shaped DIAMOND, pixel + TTC trained jointly, teacher-forced; see `docs/kinemamba_unet.md` |
| `eval_best.sh` | One-step pixel MAE of a run's `best.pt` (`R`, `DATA` override the run) |
| `eval_rollout.sh` | 20-step autoregressive rollout of a run's checkpoint (`R`, `CKPT`, `HORIZON`) |
| `eval_models.sh` | Pixels, TTC, rollout and cost of the size sweep and the -1 label run; `check` lists what is done. Then `scripts/compare_models.py` builds the tables |
| `data/convert_dataset.sh` | Existing raw dataset conversion job |
| `ttc/train_latent_ttc.sh` | Existing latent TTC head training job |
| `ttc/eval_euler.sh` | Existing Euler TTC evaluation job |
| `ttc/eval_heun.sh` | Existing Heun TTC evaluation job |

See [pixel job instructions](../docs/pixel_evaluation.md) for dataset locations,
submission commands, outputs, and resuming CV tasks.

The existing jobs were moved from the root as follows. Their workload arguments
are preserved, including their older dataset paths. Their working directory now
uses `PROJECT_DIR` or `SLURM_SUBMIT_DIR` instead of a hardcoded checkout path.

| Previous path | Current path |
| --- | --- |
| `slurm_convert_dataset.sh` | `slurm/data/convert_dataset.sh` |
| `slurm_train_latent_ttc.sh` | `slurm/ttc/train_latent_ttc.sh` |
| `slurm_train_latent_ttc_eval.sh` | `slurm/ttc/eval_euler.sh` |
| `slurm_eval_heun.sh` | `slurm/ttc/eval_heun.sh` |
