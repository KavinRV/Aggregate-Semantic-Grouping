#!/bin/bash
# Table 2, zero-shot WikiANN (F1): trained on English, tested on all the 40 languages
COMMON="--languages en --num_train_epochs 7 --learning_rate 1e-3"
ASG="--eval_languages en --eval_steps 270 --train_batch_size 16 --metric l2 --freeze_embedding"

python train_wikiann_mt5.py $COMMON --eval_steps 1050 --output_dir results/wikiann_mt5_zero_shot/base

# separate codebooks
python train_wikiann_mt5.py $COMMON --output_dir results/wikiann_mt5_zero_shot/k1024_m32 $ASG --num_clusters 1024 --num_subspaces 32
python train_wikiann_mt5.py $COMMON --output_dir results/wikiann_mt5_zero_shot/k2048_m32 $ASG --num_clusters 2048 --num_subspaces 32
python train_wikiann_mt5.py $COMMON --output_dir results/wikiann_mt5_zero_shot/k8192_m32 $ASG --num_clusters 8192 --num_subspaces 32
python train_wikiann_mt5.py $COMMON --output_dir results/wikiann_mt5_zero_shot/k1024_m64 $ASG --num_clusters 1024 --num_subspaces 64

# shared codebook
python train_wikiann_mt5.py $COMMON --output_dir results/wikiann_mt5_zero_shot/k16384_m32_shared $ASG --num_clusters 16384 --num_subspaces 32 --shared
python train_wikiann_mt5.py $COMMON --output_dir results/wikiann_mt5_zero_shot/k32768_m32_shared $ASG --num_clusters 32768 --num_subspaces 32 --shared
python train_wikiann_mt5.py $COMMON --output_dir results/wikiann_mt5_zero_shot/k32768_m64_shared $ASG --num_clusters 32768 --num_subspaces 64 --shared
