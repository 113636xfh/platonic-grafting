#!/bin/bash
set -euo pipefail
cd /home/xfh/o4_agent_pilot
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
py=~/envs/1cat-vllm-1.6.0/bin/python3
exec 9>v511/lock
flock -n 9
test ! -e v511/A_0001.npz
echo "Waiting for verified feature shards"
until [[ -s v511/keys0.json && -s v511/keys1.json && -s v511/keys2.json && -s v511/checks.json ]]; do sleep 3; done
sha256sum o4_v511*.py o4_v4_lora_sft.py o4_v5_lora_sft.py o4_agent_build_data.py ../pg_text_dec15/replay /mnt/hdd2/Small-audio_encoder/models/qwen2.5-omni-3b-q8/mmproj-Qwen2.5-Omni-3B-Q8_0.gguf /mnt/ssd2/models/Qwen4-35B-A3B-NVFP4/tokenizer-compat/chat_template.jinja > v511/provenance.tmp
mv v511/provenance.tmp v511/provenance.txt
echo "Starting A"
$py o4_v511_train.py A >v511/stageA.log 2>&1
echo "Starting B"
$py o4_v511_train.py B >v511/stageB.log 2>&1
echo "Done"

