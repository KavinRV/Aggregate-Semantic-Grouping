import math
import os
import time

import numpy as np
import torch
from sklearn.preprocessing import normalize

from .pq_faiss import PQ


def add_asg_args(parser):
    group = parser.add_argument_group("ASG")
    group.add_argument("--num_subspaces", type=int, default=1, help="Number of subspaces m. m=1 is Semantic Grouping (SG).")
    group.add_argument("--percent", type=float, default=100, help="Percentage of tokens to cluster into. 100 trains the original model.")
    group.add_argument("--num_clusters", type=int, default=None, help="Number of clusters k per codebook, used instead of --percent.")
    group.add_argument("--metric", type=str, default="l2", choices=["l2", "cos", "dot"], help="Distance metric for clustering.")
    group.add_argument("--shared", action="store_true", help="Use codebook shared across subspaces.")
    group.add_argument("--normalize_embedding", action="store_true", help="L2 normalize the token embeddings before clustering.")
    group.add_argument("--freeze_embedding", action="store_true", help="Do not train the Concept Vectors of the input embedding.")
    group.add_argument("--pq_iter", type=int, default=25, help="Number of k-means iterations.")
    group.add_argument("--pq_seed", type=int, default=23, help="Random seed for k-means.")
    group.add_argument("--codebook_dir", type=str, default="./codebooks", help="Where the reduced embeddings are cached.")


def use_asg(args):
    return args.num_clusters is not None or args.percent < 100


def get_num_clusters(num_tokens, num_subspaces, percent):
    if num_subspaces == 1:
        return int(num_tokens * percent / 100)
    return 2**round(math.log2(num_tokens * percent / 100))


def get_save_name(args, prefix=""):
    size = f"k{args.num_clusters}" if args.num_clusters is not None else f"p{args.percent:g}"
    save_name = f"{prefix}{args.model_name.rstrip('/').split('/')[-1]}_{args.metric}_m{args.num_subspaces}_{size}"
    save_name += f"_iter{args.pq_iter}_seed{args.pq_seed}"
    if args.normalize_embedding: save_name += "_norm"
    if args.shared: save_name += "_shared"
    return save_name


def split_vocab(tokenizer):
    all_tokens = tokenizer.get_vocab()
    special_tokens = sorted(all_tokens[token] for token in tokenizer.all_special_tokens)
    unused_tokens = sorted(v for k, v in all_tokens.items() if "unuse" in k or "extra_id_" in k)
    kept_tokens = special_tokens + unused_tokens
    # sorted, as fast tokenizers return the vocab in random order
    rest_tokens = sorted(set(all_tokens.values()) - set(kept_tokens))
    return kept_tokens, rest_tokens


def reduce_embedding(embedding_weights, tokenizer, metric, num_subspaces, percent=None, num_clusters=None,
                     shared=False, normalize_embedding=False, iter=25, seed=23):
    # special and unused tokens keep their own vectors, only the rest are clustered
    kept_tokens, rest_tokens = split_vocab(tokenizer)
    vocab_size, dimension = embedding_weights.shape
    sub_dim = dimension // num_subspaces

    rest_embeddings = embedding_weights[rest_tokens].numpy()
    if normalize_embedding:
        rest_embeddings = normalize(rest_embeddings, axis=1)

    if num_clusters is None:
        num_clusters = get_num_clusters(len(rest_tokens), num_subspaces, percent)
    t = time.time()
    print(f"Running Kmeans to cluster {len(rest_tokens)} -> {num_clusters} clusters... ({num_clusters / len(rest_tokens) * 100:.2f}%)")

    pq_rest = PQ(num_subspaces, num_clusters, metric=metric, shared=shared)
    pq_rest.fit(rest_embeddings, seed=seed, iter=iter)
    quantized_codes_rest = torch.from_numpy(pq_rest.encode(rest_embeddings).astype(np.int64))

    # mapping_matrix[token] = the m rows of the new embedding (ConceptIDs) that represent the token
    num_kept = len(kept_tokens)
    per_sub = num_kept + num_clusters*int(not shared)
    offset = per_sub*torch.arange(num_subspaces)
    mapping_matrix = torch.zeros(vocab_size, num_subspaces, dtype=torch.long)
    mapping_matrix[kept_tokens] = torch.arange(num_kept).unsqueeze(1) + offset
    mapping_matrix[0] = 0  # token 0 has a single row for all the subspaces
    if shared:
        mapping_matrix[rest_tokens] = num_kept*num_subspaces + quantized_codes_rest
    else:
        mapping_matrix[rest_tokens] = num_kept + quantized_codes_rest + offset

    segments = embedding_weights.view(vocab_size, num_subspaces, sub_dim)
    if shared:
        kept_emb = segments[kept_tokens].transpose(0, 1).reshape(-1, sub_dim)
        new_embedding = torch.cat([kept_emb, torch.from_numpy(pq_rest.codewords[0])], dim=0)
    else:
        # Concept Vector = average of the original segments of the tokens in the cluster
        new_embedding = torch.zeros(per_sub*num_subspaces, sub_dim)
        tokens = torch.tensor(kept_tokens + rest_tokens)
        for m in range(num_subspaces):
            rows = mapping_matrix[tokens, m]
            count = torch.bincount(rows, minlength=len(new_embedding))
            total = torch.zeros_like(new_embedding).index_add_(0, rows, segments[tokens, m])
            used = count > 0
            new_embedding[used] = total[used] / count[used].unsqueeze(1)

    print(f"Time taken for Kmeans: {time.time()-t:.2f} seconds, new embedding: {tuple(new_embedding.shape)}")
    return new_embedding, mapping_matrix


def load_or_reduce_embedding(embedding, tokenizer, args, prefix=""):
    save_path = os.path.join(args.codebook_dir, f"{get_save_name(args, prefix)}.pt")
    if os.path.exists(save_path):
        saved = torch.load(save_path)
        print(f"Loaded reduced embedding from {save_path}")
        return saved["embedding"], saved["mapping_matrix"].long()

    new_embedding, mapping_matrix = reduce_embedding(
        embedding.weight.detach().cpu(), tokenizer, args.metric, args.num_subspaces, percent=args.percent,
        num_clusters=args.num_clusters, shared=args.shared, normalize_embedding=args.normalize_embedding,
        iter=args.pq_iter, seed=args.pq_seed
    )
    os.makedirs(args.codebook_dir, exist_ok=True)
    torch.save({"embedding": new_embedding, "mapping_matrix": mapping_matrix.int()}, save_path)
    print(f"Saved reduced embedding to {save_path}")
    return new_embedding, mapping_matrix


def lookup_concepts(input_ids, mapping_matrix, word_embeddings):
    # (B, S) tokens -> (B, S, m) ConceptIDs -> (B, S, m, D/m) Concept Vectors -> (B, S, D)
    inputs_embeds = word_embeddings(mapping_matrix[input_ids])
    return inputs_embeds.view(*input_ids.shape, -1)
