"""ICUFM pretraining with database-specific discrete identifiers."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .ehrfm import BertConfig, BertEncoderLayer, Time2Vec
except ImportError:
    from models.ehrfm import BertConfig, BertEncoderLayer, Time2Vec


class IdentifierEmbedding(nn.Module):
    def __init__(self, config, vocab):
        super().__init__()
        self.cls = nn.Parameter(torch.empty(config.hidden_size))
        self.mask_embedding = nn.Parameter(torch.empty(config.hidden_size))
        self.cat_value_mask_embedding = nn.Parameter(torch.empty(config.hidden_size))
        for parameter in (self.cls, self.mask_embedding, self.cat_value_mask_embedding):
            nn.init.normal_(parameter, std=0.02)
        self.time_embed = Time2Vec(config.hidden_size)
        self.identifier_embedding = nn.Embedding(
            vocab.size, config.hidden_size, padding_idx=vocab.PAD_ID
        )
        self.value_embed = nn.Embedding(10, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.keep_ratio = 0.1

    def forward(self, time, lab_ids, value, concept_ids, value_mask, cat_pred_mask):
        value_emb = self.value_embed(value)
        categorical = concept_ids != 0
        if categorical.any():
            value_emb = value_emb.clone()
            value_emb[categorical] = self.identifier_embedding(concept_ids[categorical])
        if cat_pred_mask is not None and cat_pred_mask.any():
            value_emb[cat_pred_mask.bool()] = self.cat_value_mask_embedding
        if value_mask is not None and value_mask.any():
            probability = torch.rand_like(value_mask, dtype=torch.float)
            replace = (probability >= self.keep_ratio * 2) & value_mask
            noise = (probability < self.keep_ratio) & value_mask
            value_emb[replace] = self.mask_embedding
            value_emb[noise] += torch.randn_like(value_emb[noise]) * 0.1
        x = self.time_embed(time) + self.identifier_embedding(lab_ids) + value_emb
        x = torch.cat([self.cls[None, None].expand(x.size(0), 1, -1), x], dim=1)
        return self.dropout(x)


class IdentifierModel(nn.Module):
    def __init__(self, config, vocab):
        super().__init__()
        self.embed = IdentifierEmbedding(config, vocab)
        self.layers = nn.ModuleList([BertEncoderLayer(config) for _ in range(config.num_layers)])

    def forward(self, time, lab_ids, value, concept_ids, value_mask,
                cat_pred_mask, length):
        x = self.embed(time, lab_ids, value, concept_ids, value_mask, cat_pred_mask)
        padding = torch.zeros(x.size(0), x.size(1), device=x.device, dtype=torch.bool)
        for row, row_length in enumerate(length):
            padding[row, int(row_length) + 1:] = True
        for layer in self.layers:
            x = layer(x, padding)
        return x, padding


class IdentifierForPretraining(nn.Module):
    def __init__(self, config: BertConfig, vocab, cat_loss_weight=0.25):
        super().__init__()
        self.vocab = vocab
        self.bert = IdentifierModel(config, vocab)
        self.mlm_head = nn.Linear(config.hidden_size, 10)
        self.cat_pred_head = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size), nn.GELU(),
            nn.Linear(config.hidden_size, config.hidden_size),
        )
        self.cat_loss_weight = float(cat_loss_weight)

    @property
    def concept_embedding(self):
        return self.bert.embed.identifier_embedding

    def category_weight(self, database):
        start, size = self.vocab.concept_slice(database)
        return self.concept_embedding.weight[start:start + size]

    @staticmethod
    def normalized_category_loss(logits, targets, vocab_size):
        if vocab_size <= 1:
            return logits.sum() * 0.0
        return F.cross_entropy(logits, targets) / math.log(vocab_size)

    @staticmethod
    def aggregate_category_losses(losses):
        """Weight within-database losses by masked categorical-event counts, not equally by database."""
        return torch.cat([loss.reshape(-1) for loss in losses]).mean()

    def forward(self, time, lab_ids, value, concept_ids, database_id,
                value_mask, cat_pred_mask, length, **kwargs):
        hidden, _ = self.bert(
            time, lab_ids, value, concept_ids, value_mask, cat_pred_mask, length
        )
        hidden = hidden[:, 1:]
        if value_mask.any():
            value_logits = self.mlm_head(hidden[value_mask])
            value_loss = F.cross_entropy(value_logits, value[value_mask])
        else:
            value_logits = hidden.new_zeros((0, 10))
            value_loss = hidden.sum() * 0.0
        category_losses = []
        for database_index, database in enumerate(self.vocab.databases):
            selected = cat_pred_mask.bool() & (database_id[:, None] == database_index)
            if not selected.any():
                continue
            start, size = self.vocab.concept_slice(database)
            projected = self.cat_pred_head(hidden[selected])
            logits = projected @ self.category_weight(database).T
            targets = concept_ids[selected] - start
            category_losses.append(
                F.cross_entropy(logits, targets, reduction="none") / math.log(size)
                if size > 1 else logits.sum(dim=1) * 0.0
            )
        cat_loss = (self.aggregate_category_losses(category_losses) if category_losses
                    else hidden.sum() * 0.0)
        return value_loss + self.cat_loss_weight * cat_loss, value_logits, cat_loss
