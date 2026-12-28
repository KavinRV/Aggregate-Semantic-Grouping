import argparse

import torch
from transformers import AutoModel, AutoTokenizer

from asg.embedding import add_asg_args, load_or_reduce_embedding, split_vocab


def main():
    parser = argparse.ArgumentParser(description="Tokens that share Concept Vectors with a given token (Figure 2).")
    parser.add_argument("--model_name", type=str, default="google-bert/bert-base-multilingual-cased")
    parser.add_argument("--token", type=str, default="father")
    parser.add_argument("--subspaces", type=int, nargs="+", default=None, help="Subspaces to print, all by default.")
    parser.add_argument("--max_tokens", type=int, default=30, help="Tokens to print per subspace.")
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--cache_dir", type=str, default=None)
    add_asg_args(parser)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, cache_dir=args.cache_dir)
    embedding = AutoModel.from_pretrained(args.model_name, cache_dir=args.cache_dir).get_input_embeddings()
    _, mapping_matrix = load_or_reduce_embedding(embedding, tokenizer, args)

    rest_tokens = torch.tensor(split_vocab(tokenizer)[1])
    token_id = tokenizer.convert_tokens_to_ids(args.token)
    assert token_id in rest_tokens, f"'{args.token}' is not a (clustered) token of {args.model_name}"
    same_concept = mapping_matrix[rest_tokens] == mapping_matrix[token_id]

    print(f"\nTokens sharing the Concept Vector of '{args.token}'")
    for m in args.subspaces or range(args.num_subspaces):
        tokens = tokenizer.convert_ids_to_tokens(rest_tokens[same_concept[:, m]].tolist())
        print(f"  Subspace {m}: {len(tokens)} tokens -> {tokens[:args.max_tokens]}")

    overlap = same_concept.sum(dim=1)
    top = overlap.argsort(descending=True, stable=True)[:args.top_k]
    print(f"\nTokens sharing the most Concept Vectors with '{args.token}'")
    for token, count in zip(tokenizer.convert_ids_to_tokens(rest_tokens[top].tolist()), overlap[top].tolist()):
        print(f"  {token}: {count}/{args.num_subspaces}")


if __name__ == "__main__":
    main()
