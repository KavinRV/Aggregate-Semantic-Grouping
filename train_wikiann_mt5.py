import argparse
import functools
import json
import os

import torch
from transformers import (
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    MT5ForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)

from asg import add_asg_args, build_gst_model, use_asg
from asg.data import WikiAnnSeq2SeqDataset
from asg.metrics import compute_seq2seq_ner_metrics


def parse_arguments():
    parser = argparse.ArgumentParser(description="Sequence-to-sequence NER with mT5 on WikiANN (Table 2).")
    parser.add_argument("--model_name", type=str, default="google/mt5-small")
    parser.add_argument("--languages", nargs="+", default=None, help="Training languages, all 40 by default.")
    parser.add_argument("--eval_languages", nargs="+", default=None, help="Validation languages.")
    parser.add_argument("--test_languages", nargs="+", default=None, help="Test languages.")
    parser.add_argument("--max_source_length", type=int, default=160)
    parser.add_argument("--max_target_length", type=int, default=48)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--train_batch_size", type=int, default=64, help="Per device batch size.")
    parser.add_argument("--effective_batch_size", type=int, default=128, help="Reached with gradient accumulation.")
    parser.add_argument("--eval_batch_size", type=int, default=64)
    parser.add_argument("--eval_steps", type=int, default=13550)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="./results/wikiann_mt5")
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--wandb", action="store_true", help="Enable WandB logging.")
    add_asg_args(parser)
    return parser.parse_args()


def main():
    args = parse_arguments()
    print(args)
    set_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, cache_dir=args.cache_dir)
    model = MT5ForConditionalGeneration.from_pretrained(args.model_name, cache_dir=args.cache_dir)
    if use_asg(args):
        model = build_gst_model(model, tokenizer, args)

    train_dataset, eval_dataset, test_dataset = [
        WikiAnnSeq2SeqDataset(
            tokenizer, split, languages, args.max_source_length, args.max_target_length, args.seed, cache_dir=args.cache_dir
        )
        for split, languages in [
            ("train", args.languages), ("validation", args.eval_languages), ("test", args.test_languages)
        ]
    ]

    num_gpus = max(1, torch.cuda.device_count())
    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=max(1, args.effective_batch_size // (args.train_batch_size*num_gpus)),
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        predict_with_generate=True,
        generation_max_length=args.max_target_length,
        logging_steps=250,
        seed=args.seed,
        report_to="wandb" if args.wandb else "none",
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100),
        compute_metrics=functools.partial(compute_seq2seq_ner_metrics, tokenizer=tokenizer),
    )
    trainer.train()
    trainer.save_model(os.path.join(args.output_dir, "best_model"))

    test_metrics = trainer.predict(test_dataset, metric_key_prefix="test").metrics
    print(json.dumps(test_metrics, indent=4))
    with open(os.path.join(args.output_dir, "test_results.json"), "w") as f:
        json.dump(test_metrics, f, indent=4)


if __name__ == "__main__":
    main()
