#!/bin/bash
# Table 2, WikiANN (F1)
COMMON="--num_train_epochs 3 --train_batch_size 64 --eval_steps 13550 --learning_rate 1e-3"
ASG="--metric l2 --freeze_embedding"

python train_wikiann_mt5.py $COMMON --output_dir results/wikiann_mt5/base

# separate codebooks
python train_wikiann_mt5.py $COMMON --output_dir results/wikiann_mt5/k1024_m32 $ASG --num_clusters 1024 --num_subspaces 32
python train_wikiann_mt5.py $COMMON --output_dir results/wikiann_mt5/k2048_m32 $ASG --num_clusters 2048 --num_subspaces 32
python train_wikiann_mt5.py $COMMON --output_dir results/wikiann_mt5/k8192_m32 $ASG --num_clusters 8192 --num_subspaces 32
python train_wikiann_mt5.py $COMMON --output_dir results/wikiann_mt5/k1024_m64 $ASG --num_clusters 1024 --num_subspaces 64

# shared codebook
python train_wikiann_mt5.py $COMMON --output_dir results/wikiann_mt5/k16384_m32_shared $ASG --num_clusters 16384 --num_subspaces 32 --shared
python train_wikiann_mt5.py $COMMON --output_dir results/wikiann_mt5/k32768_m32_shared $ASG --num_clusters 32768 --num_subspaces 32 --shared
python train_wikiann_mt5.py $COMMON --output_dir results/wikiann_mt5/k32768_m64_shared $ASG --num_clusters 32768 --num_subspaces 64 --shared
