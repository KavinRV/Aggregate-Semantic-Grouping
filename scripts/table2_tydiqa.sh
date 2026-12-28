#!/bin/bash
# Table 2, TyDiQA (F1 and EM)
COMMON="--num_train_epochs 5 --train_batch_size 8 --effective_batch_size 256 --learning_rate 1e-3"
ASG="--metric l2 --freeze_embedding"

python train_tydiqa.py $COMMON --output_dir results/tydiqa/base

# separate codebooks
python train_tydiqa.py $COMMON --output_dir results/tydiqa/k1024_m32 $ASG --num_clusters 1024 --num_subspaces 32
python train_tydiqa.py $COMMON --output_dir results/tydiqa/k2048_m32 $ASG --num_clusters 2048 --num_subspaces 32
python train_tydiqa.py $COMMON --output_dir results/tydiqa/k8192_m32 $ASG --num_clusters 8192 --num_subspaces 32
python train_tydiqa.py $COMMON --output_dir results/tydiqa/k1024_m64 $ASG --num_clusters 1024 --num_subspaces 64

# shared codebook
python train_tydiqa.py $COMMON --output_dir results/tydiqa/k16384_m32_shared $ASG --num_clusters 16384 --num_subspaces 32 --shared
python train_tydiqa.py $COMMON --output_dir results/tydiqa/k32768_m32_shared $ASG --num_clusters 32768 --num_subspaces 32 --shared
python train_tydiqa.py $COMMON --output_dir results/tydiqa/k32768_m64_shared $ASG --num_clusters 32768 --num_subspaces 64 --shared
