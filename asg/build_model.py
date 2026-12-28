import copy

import torch.nn as nn

from .bert_model import GSTBertForSequenceClassification, GSTBertForTokenClassification
from .embedding import load_or_reduce_embedding
from .t5_model import GSTMT5ForConditionalGeneration
from .xlmr_model import GSTXLMRobertaForSequenceClassification, GSTXLMRobertaForTokenClassification

GST_CLASSES = {
    "BertForSequenceClassification": GSTBertForSequenceClassification,
    "BertForTokenClassification": GSTBertForTokenClassification,
    "XLMRobertaForSequenceClassification": GSTXLMRobertaForSequenceClassification,
    "XLMRobertaForTokenClassification": GSTXLMRobertaForTokenClassification,
    "MT5ForConditionalGeneration": GSTMT5ForConditionalGeneration,
}


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def print_reduction(model, model_gst):
    emb, new_emb = model.get_input_embeddings().weight, model_gst.get_input_embeddings().weight
    total, new_total = count_params(model), count_params(model_gst)
    print("=" * 30)
    print(f"Embedding: {tuple(emb.shape)} -> {tuple(new_emb.shape)}")
    print(f"Embedding Parameters: {emb.numel()} -> {new_emb.numel()} ({new_emb.numel() / emb.numel() * 100:.2f}%)")
    print(f"Model Parameters: {total} -> {new_total} ({new_total / total * 100:.2f}%)")
    print("=" * 30)


def build_gst_model(model, tokenizer, args):
    """Replaces the embedding (and the lm_head of mT5) of a pretrained model with Concept Vectors."""
    is_t5 = model.config.model_type == "mt5"

    new_embedding, mapping_matrix = load_or_reduce_embedding(model.get_input_embeddings(), tokenizer, args)
    mappings = {"mapping_matrix": mapping_matrix}
    if is_t5:
        new_out_embedding, mappings["out_mapping_matrix"] = load_or_reduce_embedding(
            model.get_output_embeddings(), tokenizer, args, prefix="lm_head_"
        )

    config = copy.deepcopy(model.config)
    config.seg = args.num_subspaces
    config.word_vocab = new_embedding.shape[0]

    model_gst = GST_CLASSES[model.__class__.__name__].from_pretrained(
        args.model_name, config=config, cache_dir=args.cache_dir, ignore_mismatched_sizes=True, **mappings
    )
    model_gst.set_input_embeddings(nn.Embedding.from_pretrained(new_embedding, freeze=args.freeze_embedding))
    if is_t5:
        model_gst.lm_head.linear.weight = nn.Parameter(new_out_embedding)

    print_reduction(model, model_gst)
    return model_gst
