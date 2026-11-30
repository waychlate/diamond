"""Autoregressive rollout: num_cond real context frames, then `horizon` predicted frames, each fed back as context.

Mirrors KineMamba's eval_rollout.py: one window per test episode, starting at its first frame, driven by the
logged actions. Reports pixel MAE (unmasked and vehicle-masked) and MSE at every rollout step, and TTC MAE/MSE
when the run trained a TTC head jointly. Step k predicts frame num_cond + k; its TTC is read from the context
that frame is predicted from, as in training.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from data import Dataset
from evaluate_pixels import add_totals, error_totals, load_model, seed_everything, with_mae
from pixel_mask import build_mask_from_fullres


def episode_window(episode, num_cond, horizon):
    """(frames, actions, ttc or None) for the episode's first num_cond + horizon frames, or None if too short."""
    need = num_cond + horizon
    observations = episode.obs
    if "final_observation" in episode.info:
        observations = torch.cat((observations, episode.info["final_observation"].unsqueeze(0)))
    dead = torch.nonzero(episode.dead, as_tuple=False).flatten()
    stop = min(len(observations), int(dead[0]) + 2) if len(dead) else len(observations)
    if min(stop, len(episode.act) + 1) < need:  # The rollout cannot cross a termination.
        return None
    ttc = episode.info.get("obs_ttc")
    ttc = ttc[:need].float().clone() if ttc is not None and len(ttc) >= need else None
    # Copies, so the rest of the episode can be freed.
    return observations[:need].clone(), episode.act[:need - 1].clone(), ttc


def rollout(sample, frames, actions, num_cond, horizon, ttc_fn=None):
    """Predicted frames (B, horizon, C, H, W) and TTC (B, horizon) or None. Only frames[:, :num_cond] are read."""
    context = frames[:, :num_cond]
    predictions, ttcs = [], []
    for k in range(horizon):
        t = num_cond + k
        act = actions[:, t - num_cond:t]
        if ttc_fn is not None:
            ttcs.append(ttc_fn(context, act))
        prediction = sample(context, act)
        predictions.append(prediction)
        context = torch.cat((context[:, 1:], prediction.unsqueeze(1)), dim=1)
    return torch.stack(predictions, dim=1), (torch.stack(ttcs, dim=1) if ttcs else None)


def save_example(path, target, prediction):
    """One row per rollout step: target | prediction."""
    def rgb(tensor):
        return tensor.detach().cpu().clamp(-1, 1).add(1).mul(127.5).byte().permute(1, 2, 0).numpy()
    rows = [np.concatenate([rgb(t), rgb(p)], axis=1) for t, p in zip(target, prediction)]
    Image.fromarray(np.concatenate(rows, axis=0)).save(path)


@torch.inference_mode()
def evaluate(dataset_path, checkpoint, output, *, config_path=None, horizon=20, sigma_data=0.15,
             seed=0, batch_size=32, order=1, examples=4, device=None):
    from omegaconf import OmegaConf

    checkpoint, dataset_path, output = Path(checkpoint).resolve(), Path(dataset_path).resolve(), Path(output).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    output.mkdir(parents=True, exist_ok=False)
    seed_everything(seed)
    cfg, agent, sampler = load_model(checkpoint, config_path, sigma_data, order, device)
    OmegaConf.save(cfg, output / "config.yaml")
    device = agent.denoiser.device
    num_cond = cfg.agent.denoiser.inner_model.num_steps_conditioning
    head = agent.denoiser.ttc_head
    ttc_fn = None if head is None else (lambda obs, act: head(agent.denoiser.extract_latent(obs, act))[0].squeeze(-1))

    dataset = Dataset(dataset_path)
    dataset.load_from_default_path()
    windows = [w for w in (episode_window(dataset.load_episode(i), num_cond, horizon)
                           for i in range(dataset.num_episodes)) if w is not None]
    if not windows:
        raise ValueError(f"No episode has {num_cond + horizon} frames before termination")
    score_ttc = ttc_fn is not None and all(w[2] is not None for w in windows)

    steps = [{} for _ in range(horizon)]
    examples_saved = 0
    for offset in tqdm(range(0, len(windows), batch_size), desc="Rollout batches"):
        batch = windows[offset:offset + batch_size]
        frames = torch.stack([w[0] for w in batch]).to(device)
        actions = torch.stack([w[1] for w in batch]).to(device)
        predictions, pred_ttc = rollout(lambda o, a: sampler.sample(o, a)[0], frames, actions, num_cond, horizon,
                                        ttc_fn if score_ttc else None)
        if not torch.isfinite(predictions).all():
            raise ValueError(f"Non-finite prediction in rollout batch starting at window {offset}")
        targets = frames[:, num_cond:]
        for k in range(horizon):
            mask = build_mask_from_fullres(targets[:, k], targets.shape[-2], targets.shape[-1])
            part = error_totals(predictions[:, k], targets[:, k], mask)
            part["squared_error"] = (predictions[:, k] - targets[:, k]).double().pow(2).sum().item()
            if score_ttc:
                target_ttc = torch.stack([w[2][num_cond + k] for w in batch]).to(device).clamp(min=0.0)
                error = (pred_ttc[:, k] - target_ttc).double()
                part["ttc_absolute_error"] = error.abs().sum().item()
                part["ttc_squared_error"] = error.pow(2).sum().item()
            add_totals(steps[k], part)
        for i in range(len(batch)):
            if examples_saved < examples:
                save_example(output / f"rollout_{examples_saved:02d}.png", targets[i], predictions[i])
                examples_saved += 1

    def metrics(totals):
        row = with_mae(totals)
        row["unmasked_mse"] = totals["squared_error"] / totals["pixel_channels"]
        row["unmasked_mse_kinemamba_scale"] = row["unmasked_mse"] / 4  # Half the range, a quarter the square.
        if score_ttc:
            row["ttc_mae"] = totals["ttc_absolute_error"] / totals["transitions"]
            row["ttc_mse"] = totals["ttc_squared_error"] / totals["transitions"]
        return row

    per_step = [{"step": k + 1, "target_frame": num_cond + k, **metrics(s)} for k, s in enumerate(steps)]
    overall = {}
    for s in steps:
        add_totals(overall, s)
    fields = ["step", "target_frame", "unmasked_mae", "masked_mae", "unmasked_mae_kinemamba_scale",
              "masked_mae_kinemamba_scale", "unmasked_mse", "unmasked_mse_kinemamba_scale"] + \
             (["ttc_mae", "ttc_mse"] if score_ttc else [])
    with (output / "steps.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in per_step)
    summary = {
        "protocol": "autoregressive_rollout_from_episode_start", "value_range": [-1, 1],
        "kinemamba_scale": "*_mae_kinemamba_scale = MAE / 2 and *_mse_kinemamba_scale = MSE / 4, pixels in [-0.5, 0.5]",
        "aggregation": "per step: sum of errors over sum of pixels or mask weights; overall pools all steps",
        "mask": "KineMamba 0c7566d soft vehicle mask; blue=1, green=0.6; target-derived",
        "ttc": ("TTC head trained jointly, read from each step's (partly predicted) context; seconds, targets clamped at 0"
                if score_ttc else "not scored: the run has no jointly trained TTC head or the data has no obs_ttc"),
        "checkpoint": str(checkpoint), "dataset": str(dataset_path), "seed": seed, "batch_size": batch_size,
        "sampler_order": order, "evaluation_sigma_data": sigma_data, "conditioning_frames": num_cond,
        "horizon": horizon, "episodes": len(windows), "dataset_episodes": dataset.num_episodes,
        "skipped_short_episodes": dataset.num_episodes - len(windows),
        "training_ttc_loss_weight": float(OmegaConf.select(cfg, "agent.denoiser.ttc_loss_weight", default=0.0)),
        "training_kinemamba_unet": bool(OmegaConf.select(cfg, "agent.denoiser.inner_model.kinemamba_unet", default=False)),
        "training_autoregressive_steps": int(OmegaConf.select(cfg, "denoiser.training.num_autoregressive_steps", default=1)),
        "overall": metrics(overall), "per_step": per_step,
    }
    pending = output / "summary.json.tmp"
    pending.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    pending.replace(output / "summary.json")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_step"}, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True, help="Converted split, e.g. folds/fold_0/test")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True, help="trainer.yaml of the run")
    parser.add_argument("--output", type=Path, required=True, help="New results directory")
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--sigma-data", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--order", type=int, choices=(1, 2), default=1)
    parser.add_argument("--examples", type=int, default=4, help="Rollout images to save")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    evaluate(args.dataset, args.checkpoint, args.output, config_path=args.config, horizon=args.horizon,
             sigma_data=args.sigma_data, seed=args.seed, batch_size=args.batch_size, order=args.order,
             examples=args.examples, device=args.device)
