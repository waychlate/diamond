"""Pick the dense-bottleneck width that gives the KineMamba-shaped DIAMOND each target parameter count.

KineMamba reaches its sizes by growing only the Mamba core between a fixed encoder and decoder (cv_params.txt at
426c79b). DIAMOND's counterpart is the dense bottleneck between its fixed down and up paths, so only
--dense-bottleneck-dim changes. Counts are the denoiser plus the joint TTC head (55.09M at width 1024).
Prints one sbatch command per size for slurm/cross_validate_kinemamba_unet.sh.
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def count(dense_dim):
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from agent import Agent

    OmegaConf.register_new_resolver("eval", eval, replace=True)
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "config")):
        cfg = compose(config_name="trainer", overrides=[
            "agent.denoiser.inner_model.num_steps_conditioning=20", "agent.denoiser.inner_model.cond_channels=240",
            "agent.denoiser.inner_model.kinemamba_unet=true", "agent.denoiser.inner_model.channels=[128,192,256,256]",
            f"agent.denoiser.inner_model.dense_bottleneck_dim={dense_dim}", "agent.denoiser.ttc_loss_weight=1.0"])
    denoiser = Agent(instantiate(cfg.agent, num_actions=cfg.env.num_actions)).denoiser
    return sum(p.numel() for p in denoiser.parameters())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=float, nargs="+", default=[75, 130, 170, 400], help="Millions of parameters")
    parser.add_argument("--multiple", type=int, default=64, help="Round the width to a multiple of this")
    args = parser.parse_args()

    # The count is linear in the width (dense_in, dense_out and the head's first layer), so two points fix it.
    base, slope = count(1024), (count(2048) - count(1024)) / 1024
    print(f"width 1024: {base / 1e6:.2f}M, {slope:,.0f} parameters per unit of width\n")
    print(f"{'target':>8} {'width':>7} {'actual':>9}")
    for target in args.targets:
        width = max(args.multiple, round((target * 1e6 - base) / slope / args.multiple) * args.multiple + 1024)
        print(f"{target:>7g}M {width:>7} {count(width) / 1e6:>8.2f}M   "
              f"sbatch --export=ALL,DENSE={width} slurm/cross_validate_kinemamba_unet.sh")


if __name__ == "__main__":
    main()
