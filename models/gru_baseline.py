"""Unidirectional GRU baselines for token- and sequence-level classification.

Unidirectionality prevents future-event access. Training uses float32; any
future mixed-precision path must retain safe GRU precision for long sequences."""
import torch
import torch.nn as nn

from models.ehrfm import BertConfig, BertEmbedding


class GRUForTokenClassification(nn.Module):
    """Embed inputs, apply a causal unidirectional GRU, and classify each position."""

    def __init__(self, config: BertConfig, num_layers=2, dropout=0.1):
        super().__init__()
        self.embed = BertEmbedding(config)
        self.gru = nn.GRU(
            config.hidden_size, config.hidden_size, num_layers,
            batch_first=True, bidirectional=False,   
            dropout=dropout if num_layers > 1 else 0,
        )
        self.classifier = nn.Linear(config.hidden_size, 1)

    def forward(self, time, lab, value, unit=None, value_mask=None, length=None,
                cat_type=None, cat_value_raw=None):
        """Return unnormalized classification logits; see the return tensor construction."""
        x = self.embed(time, lab, value, unit, value_mask,
                       cat_type=cat_type, cat_value_raw=cat_value_raw)
        x = x[:, 1:, :]                          
        if length is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                x, length.cpu(), batch_first=True, enforce_sorted=False)
            out, _ = self.gru(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        else:
            out, _ = self.gru(x)
        return self.classifier(out).squeeze(-1)


class GRUForClassification(nn.Module):
    """Unidirectional GRU sequence classifier trained from scratch without pretraining.

Use BertEmbedding, a GRU, and the final valid hidden state for fixed-window tasks."""

    def __init__(self, config: BertConfig, num_layers=2, dropout=0.1, output_dim=2):
        super().__init__()
        self.embed = BertEmbedding(config)
        self.gru = nn.GRU(
            config.hidden_size, config.hidden_size, num_layers,
            batch_first=True, bidirectional=False,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.dropout = nn.Dropout(config.dropout)
        self.classification_head = nn.Linear(config.hidden_size, output_dim)

    def forward(self, time, lab, value, unit=None, value_mask=None, length=None,
                is_event=None, cat_type=None, cat_value_raw=None, **kwargs):
        """Return unnormalized classification logits; see the return tensor construction."""
        x = self.embed(time, lab, value, unit, value_mask,
                       cat_type=cat_type, cat_value_raw=cat_value_raw)
        x = x[:, 1:, :]                          
        if length is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                x, length.cpu(), batch_first=True, enforce_sorted=False)
            _, h_n = self.gru(packed)            
        else:
            _, h_n = self.gru(x)
        last = h_n[-1]                           
        return self.classification_head(self.dropout(last))
