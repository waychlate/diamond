import os
import sys
import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from tqdm import tqdm

# Add src to path to import DIAMOND modules
sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from data.episode import Episode
from data.dataset import Dataset

def convert_data(src_dir, dst_dir, crop=True, ttc_column="obs_ttc"):
    """ttc_column: the CSV column stored as the TTC label (info['obs_ttc']), e.g. ttc_exact or ttc_path."""
    src_dir = Path(src_dir)
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    for split in ["train", "test"]:
        print(f"\nProcessing and converting {split} split...")
        
        # Check source directory for this split.
        # It expects raw files (episode_*_data.csv and episode_*_visuals.npz) to be in this directory.
        src_split_dir = src_dir / f"processed_{split}"
        if not src_split_dir.exists():
            # Fall back to checking sorted_output structure or similar if needed
            src_split_dir = src_dir / split
            if not src_split_dir.exists():
                print(f"Warning: neither 'processed_{split}' nor '{split}' subfolder exists in {src_dir}. Skipping split.")
                continue
            
        dst_split_dir = dst_dir / split
        
        # Initialize Dataset (this will manage the filesystem hierarchy)
        dataset = Dataset(dst_split_dir, name=f"{split}_dataset")
        dataset.clear()

        # Find all episodes by looking at CSV files
        csv_files = sorted(list(src_split_dir.glob("episode_*_data.csv")))
        
        for csv_file in tqdm(csv_files, desc=f"Processing {split} episodes"):
            episode_id_str = csv_file.name.split("_")[1]
            npz_file = src_split_dir / f"episode_{episode_id_str}_visuals.npz"
            
            if not npz_file.exists():
                continue
                
            # Load CSV and raw visuals NPZ
            try:
                df = pd.read_csv(csv_file)
                raw_data = np.load(npz_file)
                visuals = raw_data["visuals"]  # (T, H, W, C)
            except Exception as e:
                print(f"Error loading {csv_file.name} or corresponding npz: {e}")
                continue
            
            T = visuals.shape[0]
            if len(df) != T:
                T = min(T, len(df))
                visuals = visuals[:T]
                df = df.iloc[:T]

            # Safety check: need at least 2 frames for 1 transition
            if T <= 1:
                continue

            # --- Image Processing (Crop, Resize, Normalize & Permute) ---
            if crop:
                # 1. Convert numpy visuals to float PyTorch tensor in [0.0, 1.0] and shape (T, C, H, W)
                frames = torch.from_numpy(visuals).float().div(255.0).permute(0, 3, 1, 2)
                # Crop top=60, left=0, height=90, width=600 -> [:, :, 60:150, 0:600]
                cropped = frames[:, :, 60:150, 0:600]
                # Resize to (48, 320) and shift range from [0, 1] to [-1, 1]
                obs_all = F.interpolate(cropped, size=(48, 320), mode="bilinear", align_corners=False).mul(2.0).sub(1.0)
            else:
                # KineMamba's loader (src/utils.py resize_chw): the whole frame, bicubic with antialiasing,
                # rounded to uint8. Kept as uint8 because Episode.save truncates floats with .byte(), which would
                # shift some pixels down a level; the loader maps uint8 to x/255*2 - 1, twice KineMamba's x/255 - 0.5.
                frames = torch.from_numpy(visuals).permute(0, 3, 1, 2).float()
                resized = F.interpolate(frames, size=(48, 320), mode="bicubic", align_corners=False, antialias=True)
                obs_all = resized.round().clamp(0, 255).to(torch.uint8)

            # --- Construct DIAMOND Episode ---
            # 1. Observations: first T-1 processed frames (shape: T-1, C, H, W)
            obs = obs_all[:T-1]
            
            # 2. Actions and Rewards
            act = torch.from_numpy(df.action.values[:T-1].astype(np.int64))
            rew = torch.from_numpy(df.reward.values[:T-1].astype(np.float32))
            
            # 3. Termination & Crash Flags
            done_values = df.done.values[:T-1]
            if done_values.dtype == bool:
                done_bool = done_values
            else:
                done_bool = (done_values == True)

            if "crashed" in df:
                crashed_values = (df.crashed.values[:T-1] == 1)
            else:
                crashed_values = np.zeros(T-1, dtype=bool)

            end = torch.from_numpy((crashed_values | done_bool).astype(np.uint8))
            
            # Truncation: if episode ended without termination (e.g. timeout)
            trunc = torch.zeros_like(end)
            if not end[-1]:
                trunc[-1] = 1
                
            # 4. Info block with final_observation, obs_ttc, and crashed
            info = {
                "final_observation": obs_all[T-1]
            }
            if ttc_column != "obs_ttc" and ttc_column not in df:
                raise ValueError(f"{csv_file} has no {ttc_column} column")
            if ttc_column in df:
                raw_ttc = df[ttc_column].values[:T-1].astype(np.float32)
                if ttc_column == "obs_ttc":
                    # The original label's -1 or NaN means no lead vehicle; it has always been stored as 5.0 s.
                    raw_ttc = np.where((raw_ttc < 0) | np.isnan(raw_ttc), 5.0, raw_ttc)
                elif np.isnan(raw_ttc).any():
                    raise ValueError(f"{csv_file} has missing {ttc_column} values")
                # ttc_exact and ttc_path are stored as they are: in the neg1 data, -1 (no collision) is the target.
                info["obs_ttc"] = torch.from_numpy(raw_ttc)

            if "crashed" in df:
                info["crashed"] = torch.from_numpy(crashed_values.astype(np.uint8))

            # 5. Create and Add Episode
            episode = Episode(obs, act, rew, end, trunc, info)
            dataset.add_episode(episode)
            
        # Finalize dataset metadata (writes info.pt)
        dataset.save_to_default_path()
        print(f"Finished {split} split. {dataset}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge image processing and external data conversion for DIAMOND dataset format.")
    parser.add_argument("--src_dir", type=str, default="", help="Source directory containing episode CSV and visuals NPZ files.")
    parser.add_argument("--dst_dir", type=str, default="", help="Destination folder to write the preprocessed DIAMOND .pt files.")
    args = parser.parse_args()

    convert_data(args.src_dir, args.dst_dir)
