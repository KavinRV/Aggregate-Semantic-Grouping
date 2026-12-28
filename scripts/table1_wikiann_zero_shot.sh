#!/bin/bash
# Table 1, zero-shot WikiANN (F1): trained on English, tested on all the 40 languages
MBERT=google-bert/bert-base-multilingual-cased
XLMR=FacebookAI/xlm-roberta-base
COMMON="--dataset wikiann --languages en --eval_languages en --label_all_tokens --num_train_epochs 5 --eval_steps 260 --learning_rate 5e-5"
SG="--num_subspaces 1 --percent 40 --metric cos"
ASG="--num_subspaces 48 --metric cos"

python train_ner.py $COMMON --model_name $MBERT --output_dir results/wikiann_zero_shot/mbert_base
python train_ner.py $COMMON --model_name $MBERT --output_dir results/wikiann_zero_shot/mbert_sg $SG
python train_ner.py $COMMON --model_name $MBERT --output_dir results/wikiann_zero_shot/mbert_asg_k512_m48 $ASG --num_clusters 512

python train_ner.py $COMMON --model_name $XLMR --output_dir results/wikiann_zero_shot/xlmr_base
python train_ner.py $COMMON --model_name $XLMR --output_dir results/wikiann_zero_shot/xlmr_sg $SG
python train_ner.py $COMMON --model_name $XLMR --output_dir results/wikiann_zero_shot/xlmr_asg_k1024_m48 $ASG --num_clusters 1024
