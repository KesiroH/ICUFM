"""Downstream classification with database-specific identifiers."""

import torch
import torch.nn as nn

from models.ehrfm import BertEncoderLayer, Time2Vec, _masked_mean


class IdentifierEmbedding(nn.Module):
    def __init__(self, config, vocab_size):
        super().__init__()
        self.cls = nn.Parameter(torch.empty(config.hidden_size))
        self.mask_embedding = nn.Parameter(torch.empty(config.hidden_size),
                                           requires_grad=False)
        self.cat_value_mask_embedding = nn.Parameter(
            torch.empty(config.hidden_size), requires_grad=False
        )
        nn.init.normal_(self.cls, std=0.02)
        nn.init.normal_(self.mask_embedding, std=0.02)
        nn.init.normal_(self.cat_value_mask_embedding, std=0.02)
        self.time_embed = Time2Vec(config.hidden_size)
        self.identifier_embedding = nn.Embedding(
            vocab_size, config.hidden_size, padding_idx=0
        )
        self.value_embed = nn.Embedding(10, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, time, lab_ids, value, concept_ids):
        value_emb = self.value_embed(value.clamp_min(0))
        categorical = concept_ids != 0
        if categorical.any():
            value_emb = value_emb.clone()
            value_emb[categorical] = self.identifier_embedding(concept_ids[categorical])
        x = self.time_embed(time) + self.identifier_embedding(lab_ids) + value_emb
        x = torch.cat([self.cls[None, None].expand(x.size(0), 1, -1), x], dim=1)
        return self.dropout(x)


class IdentifierModel(nn.Module):
    def __init__(self, config, vocab_size):
        super().__init__()
        self.embed = IdentifierEmbedding(config, vocab_size)
        self.layers = nn.ModuleList([
            BertEncoderLayer(config) for _ in range(config.num_layers)
        ])

    def forward(self, time, lab_ids, value, concept_ids, length):
        x = self.embed(time, lab_ids, value, concept_ids)
        padding = torch.zeros(x.size(0), x.size(1), device=x.device, dtype=torch.bool)
        for row, row_length in enumerate(length):
            padding[row, int(row_length) + 1:] = True
        for layer in self.layers:
            x = layer(x, padding)
        return x, padding


class IdentifierForClassification(nn.Module):
    def __init__(self, config, vocab_size, output_dim=2):
        super().__init__()
        self.bert = IdentifierModel(config, vocab_size)
        self.dropout = nn.Dropout(config.dropout)
        self.proj = nn.Linear(config.hidden_size * 2, config.hidden_size)
        self.classification_head = nn.Linear(config.hidden_size, output_dim)

    def forward(self, time, lab_ids, value, concept_ids, length,
                return_hiddens=False, **kwargs):
        hidden, padding = self.bert(time, lab_ids, value, concept_ids, length)
        cls = hidden[:, 0]
        mean = _masked_mean(hidden[:, 1:], ~padding[:, 1:])
        pooled = self.proj(torch.cat([cls, mean], dim=-1))
        logits = self.classification_head(self.dropout(pooled))
        return (logits, pooled) if return_hiddens else logits


def freeze_identifier_backbone_for_target(model, target_start):
    """Freeze the backbone; update only newly added target-site ID rows and the classifier."""
    for parameter in model.bert.parameters():
        parameter.requires_grad = False
    weight = model.bert.embed.identifier_embedding.weight
    weight.requires_grad = True

    def zero_public_rows(gradient):
        gradient = gradient.clone()
        gradient[:target_start] = 0
        return gradient

    hook = weight.register_hook(zero_public_rows)
    return hook
