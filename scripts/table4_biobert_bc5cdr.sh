#!/bin/bash
# Table 4, BioBERT on BC5CDR (F1)
COMMON="--dataset bc5cdr --model_name dmis-lab/biobert-v1.1 --num_train_epochs 10 --train_batch_size 128 --eval_steps 40 --learning_rate 1e-4"

python train_ner.py $COMMON --output_dir results/bc5cdr/biobert_base
python train_ner.py $COMMON --output_dir results/bc5cdr/biobert_sg --metric l2 --num_subspaces 1 --percent 40
python train_ner.py $COMMON --output_dir results/bc5cdr/biobert_asg_k128_m48 --metric l2 --num_subspaces 48 --num_clusters 128
python train_ner.py $COMMON --output_dir results/bc5cdr/biobert_asg_k512_m48 --metric cos --num_subspaces 48 --num_clusters 512
