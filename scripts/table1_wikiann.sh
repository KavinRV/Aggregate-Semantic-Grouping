#!/bin/bash
# Table 1, WikiANN (F1)
MBERT=google-bert/bert-base-multilingual-cased
XLMR=FacebookAI/xlm-roberta-base
COMMON="--dataset wikiann --label_all_tokens --num_train_epochs 2 --learning_rate 5e-5"
SG="--num_subspaces 1 --percent 40 --metric cos"
ASG="--num_subspaces 48 --metric cos"

python train_ner.py $COMMON --model_name $MBERT --eval_steps 2250 --output_dir results/wikiann/mbert_base
python train_ner.py $COMMON --model_name $MBERT --eval_steps 4500 --output_dir results/wikiann/mbert_sg $SG
python train_ner.py $COMMON --model_name $MBERT --eval_steps 4500 --output_dir results/wikiann/mbert_asg_k512_m48 $ASG --num_clusters 512

python train_ner.py $COMMON --model_name $XLMR --eval_steps 9000 --output_dir results/wikiann/xlmr_base
python train_ner.py $COMMON --model_name $XLMR --eval_steps 4500 --output_dir results/wikiann/xlmr_sg $SG
python train_ner.py $COMMON --model_name $XLMR --eval_steps 4500 --output_dir results/wikiann/xlmr_asg_k1024_m48 $ASG --num_clusters 1024
