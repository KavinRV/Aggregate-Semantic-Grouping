import argparse
import json
import os

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, set_seed

from asg import add_asg_args, build_gst_model, use_asg
from asg.data import load_xnli


def parse_arguments():
    parser = argparse.ArgumentParser(description="Natural language inference with mBERT / XLM-R on XNLI (Table 1).")
    parser.add_argument("--model_name", type=str, default="google-bert/bert-base-multilingual-cased")
    parser.add_argument("--zero_shot", action="store_true", help="Train on English, evaluate on the other 14 languages.")
    parser.add_argument("--max_seq_length", type=int, default=160)
    parser.add_argument("--num_train_epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--eval_steps", type=int, default=2000)
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--num_proc", type=int, default=8, help="Number of processes for tokenization.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="./results/xnli")
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--wandb", action="store_true", help="Enable WandB logging.")
    add_asg_args(parser)
    return parser.parse_args()


def evaluate(model, loader, device):
    model.eval()
    eval_loss, eval_acc, eval_f1 = 0, 0, 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            labels, preds = batch["labels"].cpu().numpy(), outputs.logits.argmax(-1).cpu().numpy()
            eval_loss += outputs.loss.item()
            eval_acc += accuracy_score(labels, preds)
            eval_f1 += f1_score(labels, preds, average="weighted")
    model.train()
    return {"loss": eval_loss / len(loader), "acc": eval_acc / len(loader), "f1": eval_f1 / len(loader)}


def main():
    args = parse_arguments()
    print(args)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, cache_dir=args.cache_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=3, cache_dir=args.cache_dir)
    if use_asg(args):
        model = build_gst_model(model, tokenizer, args)
    model.to(device)

    dataset = load_xnli(tokenizer, args.zero_shot, args.max_seq_length, args.num_proc, args.cache_dir)
    collator = DataCollatorWithPadding(tokenizer)
    train_loader = DataLoader(dataset["train"], shuffle=True, batch_size=args.batch_size, collate_fn=collator)
    eval_loader = DataLoader(dataset["validation"], batch_size=args.batch_size, collate_fn=collator)
    test_loader = DataLoader(dataset["test"], batch_size=args.batch_size, collate_fn=collator)

    if args.wandb:
        import wandb
        wandb.init(project="asg-xnli", config=vars(args))

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, betas=(0.9, args.adam_beta2), weight_decay=args.weight_decay
    )
    os.makedirs(args.output_dir, exist_ok=True)
    best_path = os.path.join(args.output_dir, "best_model.pt")
    best = {"acc": 0}
    step_counter = 0
    model.train()
    for epoch in range(args.num_train_epochs):
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}"):
            optimizer.zero_grad()
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()

            if step_counter % args.eval_steps == 0:
                metrics = evaluate(model, eval_loader, device)
                print(f"Epoch: {epoch}, Step: {step_counter}, Train Loss: {loss.item():.4f}, Eval: {metrics}")
                if args.wandb:
                    wandb.log({"Train Loss": loss.item(), **{f"Eval {k}": v for k, v in metrics.items()}}, step=step_counter)
                if metrics["acc"] >= best["acc"]:
                    best = {"step": step_counter, **metrics}
                    torch.save(model.state_dict(), best_path)
            step_counter += 1
            if step_counter == args.max_steps:
                break
        if step_counter == args.max_steps:
            break

    results = {"best_validation": best, "last_model_test": evaluate(model, test_loader, device)}
    model.load_state_dict(torch.load(best_path))
    results["best_model_test"] = evaluate(model, test_loader, device)
    print(json.dumps(results, indent=4))
    if args.wandb:
        wandb.log({f"Test {k}": v for k, v in results["best_model_test"].items()})
    with open(os.path.join(args.output_dir, "test_results.json"), "w") as f:
        json.dump(results, f, indent=4)


if __name__ == "__main__":
    main()
