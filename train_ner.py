import argparse
import functools
import json
import os

import torch
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
    set_seed,
)

from asg import add_asg_args, build_gst_model, use_asg
from asg.data import TokenClassificationDataset
from asg.metrics import compute_token_ner_metrics


def parse_arguments():
    parser = argparse.ArgumentParser(description="NER with BERT / XLM-R on WikiANN (Table 1) and BC5CDR (Tables 3 and 4).")
    parser.add_argument("--model_name", type=str, default="google-bert/bert-base-multilingual-cased")
    parser.add_argument("--dataset", type=str, default="wikiann", choices=["wikiann", "bc5cdr"])
    parser.add_argument("--languages", nargs="+", default=None, help="WikiANN training languages, all 40 by default.")
    parser.add_argument("--eval_languages", nargs="+", default=None, help="WikiANN validation languages.")
    parser.add_argument("--test_languages", nargs="+", default=None, help="WikiANN test languages.")
    parser.add_argument("--label_all_tokens", action="store_true", help="Label all subword tokens instead of just the first.")
    parser.add_argument("--max_seq_length", type=int, default=160)
    parser.add_argument("--num_train_epochs", type=int, default=2)
    parser.add_argument("--train_batch_size", type=int, default=64, help="Per device batch size.")
    parser.add_argument("--effective_batch_size", type=int, default=128, help="Reached with gradient accumulation.")
    parser.add_argument("--eval_batch_size", type=int, default=128)
    parser.add_argument("--eval_steps", type=int, default=4500)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="./results/ner")
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--wandb", action="store_true", help="Enable WandB logging.")
    add_asg_args(parser)
    return parser.parse_args()


def main():
    args = parse_arguments()
    print(args)
    set_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, cache_dir=args.cache_dir, use_fast=True)
    train_dataset, eval_dataset, test_dataset = [
        TokenClassificationDataset(
            tokenizer, args.dataset, split, languages, args.max_seq_length, args.seed, args.label_all_tokens, args.cache_dir
        )
        for split, languages in [
            ("train", args.languages), ("validation", args.eval_languages), ("test", args.test_languages)
        ]
    ]
    label_list = train_dataset.label_list

    model = AutoModelForTokenClassification.from_pretrained(
        args.model_name, cache_dir=args.cache_dir, num_labels=len(label_list),
        id2label=dict(enumerate(label_list)), label2id={label: i for i, label in enumerate(label_list)}
    )
    if use_asg(args):
        model = build_gst_model(model, tokenizer, args)

    num_gpus = max(1, torch.cuda.device_count())
    training_args = TrainingArguments(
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
        logging_steps=100,
        seed=args.seed,
        report_to="wandb" if args.wandb else "none",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=functools.partial(compute_token_ner_metrics, label_list=label_list),
    )
    trainer.train()
    trainer.save_model(os.path.join(args.output_dir, "best_model"))

    test_metrics = trainer.predict(test_dataset, metric_key_prefix="test").metrics
    print(json.dumps(test_metrics, indent=4))
    with open(os.path.join(args.output_dir, "test_results.json"), "w") as f:
        json.dump(test_metrics, f, indent=4)


if __name__ == "__main__":
    main()
