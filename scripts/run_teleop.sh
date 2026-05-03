#!/bin/bash

# --- Terminal 1: lerobot ---
(
    conda activate g1-agent
    cd /lerobot
    python src/lerobot/robots/unitree_g1/run_g1_server.py --dex3
) &

# --- Terminal 2: teleimager ---
(
    conda activate teleimager
    cd /teleimager
    teleimager-server --rs
) &

# --- Terminal 3: xr_teleoperate ---
conda activate tv
cd /xr_teleoperate/teleop
export LD_LIBRARY_PATH="/root/miniconda3/envs/tv/lib:${LD_LIBRARY_PATH}"
python teleop_hand_and_arm.py --input-mode=hand --arm=G1_29 --ee=dex3 --record