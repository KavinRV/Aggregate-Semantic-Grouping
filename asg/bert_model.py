import torch
import torch.nn as nn
from transformers import BertForSequenceClassification, BertForTokenClassification, BertModel

from .embedding import lookup_concepts


class GSTBertModel(BertModel):
    def __init__(self, config, add_pooling_layer=True, mapping_matrix=None):
        super().__init__(config, add_pooling_layer=add_pooling_layer)
        self.embeddings.word_embeddings = nn.Embedding(config.word_vocab, config.hidden_size // config.seg)
        if mapping_matrix is None:
            mapping_matrix = torch.zeros(config.vocab_size, config.seg, dtype=torch.long)
        self.register_buffer("mapping_matrix", mapping_matrix)
        self.post_init()

    def forward(self, input_ids=None, inputs_embeds=None, **kwargs):
        if input_ids is not None:
            inputs_embeds = lookup_concepts(input_ids, self.mapping_matrix, self.embeddings.word_embeddings)
        return super().forward(inputs_embeds=inputs_embeds, **kwargs)


class GSTBertForSequenceClassification(BertForSequenceClassification):
    def __init__(self, config, mapping_matrix=None):
        super().__init__(config)
        self.bert = GSTBertModel(config, mapping_matrix=mapping_matrix)
        self.post_init()


class GSTBertForTokenClassification(BertForTokenClassification):
    def __init__(self, config, mapping_matrix=None):
        super().__init__(config)
        self.bert = GSTBertModel(config, add_pooling_layer=False, mapping_matrix=mapping_matrix)
        self.post_init()
