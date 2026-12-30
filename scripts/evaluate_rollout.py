"""Autoregressive rollout: num_cond real context frames, then `horizon` predicted frames, each fed back as context.

Mirrors KineMamba's eval_rollout.py: one window per test episode, starting at its first frame, driven by the
logged actions. Reports pixel MAE (unmasked and vehicle-masked) at every rollout step, pooled over episodes and per
episode, and TTC MAE when the run trained a TTC head jointly. Step k predicts frame num_cond + k; its TTC is read
from the context that frame is predicted from, as in training. Saves the median-error episode's frames
(median by masked MAE pooled over the rollout) for scripts/plot_rollout.py.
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


DIVIDER_WIDTH = 4  # Pixels of black between ground truth and prediction in rollout_XX.png


def to_uint8(frames):
    """[-1, 1] (..., C, H, W) -> uint8 (..., H, W, C) on the CPU."""
    return frames.detach().cpu().clamp(-1, 1).add(1).mul(127.5).round().byte().movedim(-3, -1)


def median_episode(per_episode):
    """Index of the median episode by masked MAE pooled over the rollout (the lower median; must have vehicles)."""
    scored = [(t["masked_absolute_error"] / t["mask_weight_channels"], i)
              for i, t in enumerate(per_episode) if t["mask_weight_channels"] > 0]
    if not scored:
        raise ValueError("No episode has vehicle pixels in its rollout targets")
    scored.sort()
    return scored[(len(scored) - 1) // 2][1]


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
    episode_ids, windows = [], []
    for i in range(dataset.num_episodes):
        window = episode_window(dataset.load_episode(i), num_cond, horizon)
        if window is not None:
            episode_ids.append(i)
            windows.append(window)
    if not windows:
        raise ValueError(f"No episode has {num_cond + horizon} frames before termination")
    score_ttc = ttc_fn is not None and all(w[2] is not None for w in windows)

    steps = [{} for _ in range(horizon)]
    per_episode = [{} for _ in windows]  # Pooled over the rollout, for picking the median episode
    predictions_uint8 = []
    episode_rows = []
    for offset in tqdm(range(0, len(windows), batch_size), desc="Rollout batches"):
        batch = windows[offset:offset + batch_size]
        frames = torch.stack([w[0] for w in batch]).to(device)
        actions = torch.stack([w[1] for w in batch]).to(device)
        predictions, pred_ttc = rollout(lambda o, a: sampler.sample(o, a)[0], frames, actions, num_cond, horizon,
                                        ttc_fn if score_ttc else None)
        if not torch.isfinite(predictions).all():
            raise ValueError(f"Non-finite prediction in rollout batch starting at window {offset}")
        predictions_uint8.append(to_uint8(predictions))
        targets = frames[:, num_cond:]
        for k in range(horizon):
            mask = build_mask_from_fullres(targets[:, k], targets.shape[-2], targets.shape[-1])
            part = error_totals(predictions[:, k], targets[:, k], mask)
            if score_ttc:
                target_ttc = torch.stack([w[2][num_cond + k] for w in batch]).to(device)
                ttc_error = (pred_ttc[:, k] - target_ttc).double().abs()
                # "No collision" is 21 or -1 depending on the label; without it, runs on either label compare.
                collision = (target_ttc >= 0) & (target_ttc <= 20)
                part["ttc_absolute_error"] = ttc_error.sum().item()
                part["ttc_collision_absolute_error"] = ttc_error[collision].sum().item()
                part["ttc_collision_transitions"] = int(collision.sum().item())
            add_totals(steps[k], part)
            for i in range(len(batch)):
                single = error_totals(predictions[i:i + 1, k], targets[i:i + 1, k], mask[i:i + 1])
                add_totals(per_episode[offset + i], single)
                row = with_mae(single)
                episode_rows.append({"episode_id": episode_ids[offset + i], "step": k + 1,
                                     "unmasked_mae": row["unmasked_mae"], "masked_mae": row["masked_mae"],
                                     "mask_weight_channels": row["mask_weight_channels"]})
        for i in range(len(batch)):
            if offset + i < examples:
                divider = np.zeros((targets.shape[-2], DIVIDER_WIDTH, 3), dtype=np.uint8)  # Black line between the two
                rows = [np.concatenate([t, divider, p], axis=1)
                        for t, p in zip(to_uint8(targets[i]), predictions_uint8[-1][i].numpy())]
                Image.fromarray(np.concatenate(rows, axis=0)).save(output / f"rollout_{offset + i:02d}.png")

    def metrics(totals):
        row = with_mae(totals)
        if score_ttc:
            row["ttc_mae"] = totals["ttc_absolute_error"] / totals["transitions"]
            row["ttc_collision_mae"] = (totals["ttc_collision_absolute_error"] / totals["ttc_collision_transitions"]
                                        if totals["ttc_collision_transitions"] else None)
        return row

    per_step = [{"step": k + 1, "target_frame": num_cond + k, **metrics(s)} for k, s in enumerate(steps)]
    overall = {}
    for s in steps:
        add_totals(overall, s)
    fields = ["step", "target_frame", "unmasked_mae", "masked_mae", "unmasked_mae_kinemamba_scale",
              "masked_mae_kinemamba_scale"] + (["ttc_mae", "ttc_collision_mae"] if score_ttc else [])
    with (output / "steps.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in per_step)
    with (output / "episode_steps.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["episode_id", "step", "unmasked_mae", "masked_mae", "mask_weight_channels"])
        writer.writeheader()
        writer.writerows(episode_rows)

    median = median_episode(per_episode)
    all_predictions = torch.cat(predictions_uint8)
    np.savez_compressed(output / "median_episode.npz", episode_id=episode_ids[median],
                        masked_mae=with_mae(per_episode[median])["masked_mae"],
                        targets=to_uint8(windows[median][0][num_cond:]).numpy(),
                        predictions=all_predictions[median].numpy())

    summary = {
        "protocol": "autoregressive_rollout_from_episode_start", "value_range": [-1, 1],
        "kinemamba_scale": "*_mae_kinemamba_scale = MAE / 2, pixels in [-0.5, 0.5]",
        "aggregation": "per step: sum of absolute errors over sum of pixels or mask weights; overall pools all steps",
        "mask": "KineMamba 0c7566d soft vehicle mask; blue=1, green=0.6; target-derived",
        "ttc": ("TTC head trained jointly, read from each step's (partly predicted) context; seconds, targets unclamped (-1 = no collision in the neg1 data)"
                if score_ttc else "not scored: the run has no jointly trained TTC head or the data has no obs_ttc"),
        "checkpoint": str(checkpoint), "dataset": str(dataset_path), "seed": seed, "batch_size": batch_size,
        "sampler_order": order, "evaluation_sigma_data": sigma_data, "conditioning_frames": num_cond,
        "horizon": horizon, "episodes": len(windows), "dataset_episodes": dataset.num_episodes,
        "skipped_short_episodes": dataset.num_episodes - len(windows),
        "median_episode_id": episode_ids[median],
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
    parser.add_argument("--examples", type=int, default=4, help="Full rollout strips to save (target | prediction)")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    evaluate(args.dataset, args.checkpoint, args.output, config_path=args.config, horizon=args.horizon,
             sigma_data=args.sigma_data, seed=args.seed, batch_size=args.batch_size, order=args.order,
             examples=args.examples, device=args.device)
