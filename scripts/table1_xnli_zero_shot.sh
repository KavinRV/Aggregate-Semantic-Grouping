#!/bin/bash
# Table 1, zero-shot XNLI (Accuracy): trained on English
MBERT=google-bert/bert-base-multilingual-cased
XLMR=FacebookAI/xlm-roberta-base
COMMON="--zero_shot --num_train_epochs 5"
SG="--num_subspaces 1 --percent 40 --metric l2 --normalize_embedding --pq_seed 1234 --freeze_embedding --adam_beta2 0.99"
ASG="--num_subspaces 48 --metric l2 --pq_iter 50 --freeze_embedding --adam_beta2 0.99"

python train_xnli.py $COMMON --model_name $MBERT --output_dir results/xnli_zero_shot/mbert_base
python train_xnli.py $COMMON --model_name $MBERT --output_dir results/xnli_zero_shot/mbert_sg $SG
python train_xnli.py $COMMON --model_name $MBERT --output_dir results/xnli_zero_shot/mbert_asg_k512_m48 $ASG --num_clusters 512

python train_xnli.py $COMMON --model_name $XLMR --output_dir results/xnli_zero_shot/xlmr_base
python train_xnli.py $COMMON --model_name $XLMR --output_dir results/xnli_zero_shot/xlmr_sg $SG
python train_xnli.py $COMMON --model_name $XLMR --output_dir results/xnli_zero_shot/xlmr_asg_k1024_m48 $ASG --num_clusters 1024
