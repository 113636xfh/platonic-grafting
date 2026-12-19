#!/bin/bash
set -euo pipefail
cd /home/xfh/o4_agent_pilot
exec 9>v511/lock
flock -n 9
test -s v511/stageA.npz.ack
test ! -e v511/stageB.npz
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
echo "$(cat v511/stageA.npz.ack)  v511/stageA.npz" | sha256sum -c -
sha256sum o4_v511_train.py o4_v511_retry2.sh >v511/retry2_sources.txt
exec ~/envs/1cat-vllm-1.6.0/bin/python3 o4_v511_train.py B
