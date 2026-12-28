import functools

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import MT5ForConditionalGeneration
from transformers.models.mt5.modeling_mt5 import MT5Stack

from .embedding import lookup_concepts


class GSTLinear(nn.Module):
    def __init__(self, nn_linear, mapping_matrix):
        super().__init__()
        self.linear = nn_linear
        self.register_buffer("mapping_matrix", mapping_matrix)

    def forward(self, input):
        # dynamically gather based on mapping matrix every time
        weight = self.linear.weight[self.mapping_matrix].view(self.mapping_matrix.shape[0], -1).contiguous()
        return F.linear(input, weight)


class GSTMT5Stack(MT5Stack):
    def __init__(self, config, embed_tokens=None, mapping_matrix=None):
        super().__init__(config, embed_tokens)
        self.register_buffer("mapping_matrix", mapping_matrix)

    @functools.wraps(MT5Stack.forward)  # generate() filters its arguments with the signature
    def forward(self, input_ids=None, inputs_embeds=None, **kwargs):
        if input_ids is not None:
            inputs_embeds = lookup_concepts(input_ids, self.mapping_matrix, self.embed_tokens)
        return super().forward(inputs_embeds=inputs_embeds, **kwargs)


class GSTMT5ForConditionalGeneration(MT5ForConditionalGeneration):
    def __init__(self, config, mapping_matrix=None, out_mapping_matrix=None):
        super().__init__(config)
        if mapping_matrix is None:
            mapping_matrix = torch.zeros(config.vocab_size, config.seg, dtype=torch.long)
        if out_mapping_matrix is None:
            out_mapping_matrix = torch.zeros(config.vocab_size, config.seg, dtype=torch.long)

        sub_dim = config.d_model // config.seg
        self.shared = nn.Embedding(config.word_vocab, sub_dim)
        self.encoder = GSTMT5Stack(self.encoder.config, self.shared, mapping_matrix)
        self.decoder = GSTMT5Stack(self.decoder.config, self.shared, mapping_matrix)
        self.lm_head = GSTLinear(nn.Linear(sub_dim, config.word_vocab, bias=False), out_mapping_matrix)
        self.post_init()

    def _init_weights(self, module):
        # shared and lm_head are set from the codebooks
        if module is not self:
            super()._init_weights(module)
