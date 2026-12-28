#!/bin/bash
# Table 1, XNLI (Accuracy and F1)
MBERT=google-bert/bert-base-multilingual-cased
XLMR=FacebookAI/xlm-roberta-base
SG="--num_subspaces 1 --percent 40 --metric l2 --normalize_embedding --pq_seed 1234 --freeze_embedding --adam_beta2 0.99"
ASG="--num_subspaces 48 --metric l2 --pq_iter 50 --freeze_embedding --adam_beta2 0.99"

python train_xnli.py --model_name $MBERT --output_dir results/xnli/mbert_base
python train_xnli.py --model_name $MBERT --output_dir results/xnli/mbert_sg $SG
python train_xnli.py --model_name $MBERT --output_dir results/xnli/mbert_asg_k512_m48 $ASG --num_clusters 512

python train_xnli.py --model_name $XLMR --output_dir results/xnli/xlmr_base
python train_xnli.py --model_name $XLMR --output_dir results/xnli/xlmr_sg $SG
python train_xnli.py --model_name $XLMR --output_dir results/xnli/xlmr_asg_k1024_m48 $ASG --num_clusters 1024
