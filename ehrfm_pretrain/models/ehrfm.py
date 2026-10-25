import torch
import torch.nn as nn
import torch.nn.functional as F


class BertConfig:
    def __init__(self, embed_size=768, hidden_size=128, num_layers=2, num_heads=4, max_len=128, dropout=0.1):
        self.embed_size = embed_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.max_len = max_len
        self.dropout = dropout


class Time2Vec(nn.Module):
    def __init__(self, out_features: int, activation=torch.sin):
        super().__init__()
        self.out_features = out_features
        self.activation = activation
        self.w0 = nn.Parameter(torch.randn(1))
        self.b0 = nn.Parameter(torch.randn(1))
        self.wn = nn.Parameter(torch.randn(out_features - 1))
        self.bn = nn.Parameter(torch.randn(out_features - 1))

    def forward(self, t: torch.Tensor):
        v0 = self.w0 * t + self.b0
        v1 = self.activation(t.unsqueeze(-1) * self.wn + self.bn)
        return torch.cat([v0.unsqueeze(-1), v1], dim=-1)


class BertEmbedding(nn.Module):
    def __init__(self, config: BertConfig, keep_ratio=0.1):
        super().__init__()
        self.cls = nn.Parameter(torch.empty(config.hidden_size))
        nn.init.normal_(self.cls, std=0.02)

        # Numerical value mask embedding
        self.mask_embedding = nn.Parameter(torch.empty(config.hidden_size))
        nn.init.normal_(self.mask_embedding, std=0.02)

        # Categorical value mask embedding (single, replaces old diag/proc/drug_mask_embedding)
        self.cat_value_mask_embedding = nn.Parameter(torch.empty(config.hidden_size))
        nn.init.normal_(self.cat_value_mask_embedding, std=0.02)

        self.time_embed = Time2Vec(config.hidden_size)
        self.lab_embed = nn.Linear(config.embed_size, config.hidden_size)
        self.value_embed = nn.Embedding(10, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.keep_ratio = keep_ratio

    def forward(self, time, lab, value, unit=None,
                value_mask=None, cat_type=None, cat_pred_mask=None,
                cat_value_raw=None):
        time_emb = self.time_embed(time)
        lab_emb = self.lab_embed(lab)        # (B, L, hidden_size)
        value_emb = self.value_embed(value)  # (B, L, hidden_size)

        # Override value_emb for categorical events using lab_embed (shared projection)
        if cat_type is not None and cat_value_raw is not None:
            cat_mask = (cat_type != 0)
            if cat_mask.any():
                value_emb = value_emb.clone()
                value_emb[cat_mask] = self.lab_embed(cat_value_raw[cat_mask])

        # Save original cat value embedding before masking
        cat_original_emb = None
        if cat_pred_mask is not None and cat_pred_mask.any():
            cat_original_emb = value_emb.detach().clone()

        # Apply categorical value mask
        if cat_pred_mask is not None:
            cat_pred_mask_bool = cat_pred_mask.bool()
            if cat_pred_mask_bool.any():
                value_emb[cat_pred_mask_bool] = self.cat_value_mask_embedding

        # Apply numerical value mask
        if value_mask is not None:
            mask_prob = torch.rand_like(value_mask, dtype=torch.float)
            mask_embedding_mask = (mask_prob >= self.keep_ratio * 2) & value_mask
            noise_mask = (mask_prob < self.keep_ratio) & value_mask
            value_emb[mask_embedding_mask] = self.mask_embedding
            noise = torch.randn_like(value_emb[noise_mask]) * 0.1
            value_emb[noise_mask] = value_emb[noise_mask] + noise

        x = time_emb + lab_emb + value_emb
        x = torch.cat([self.cls.unsqueeze(0).expand(x.size(0), 1, -1), x], dim=1)
        return self.dropout(x), cat_original_emb


class BertEncoderLayer(nn.Module):
    def __init__(self, config: BertConfig):
        super().__init__()
        self.attn = nn.MultiheadAttention(config.hidden_size, config.num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(config.hidden_size)
        self.ff = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size * 2),
            nn.GELU(),
            nn.Linear(config.hidden_size * 2, config.hidden_size),
        )
        self.norm2 = nn.LayerNorm(config.hidden_size)

    def forward(self, x, key_padding_mask=None):
        attn_output, _ = self.attn(x, x, x, key_padding_mask=key_padding_mask)
        x = self.norm1(x + attn_output)
        ff_output = self.ff(x)
        x = self.norm2(x + ff_output)
        return x


class BertModel(nn.Module):
    def __init__(self, config: BertConfig):
        super().__init__()
        self.embed = BertEmbedding(config)
        self.layers = nn.ModuleList([BertEncoderLayer(config) for _ in range(config.num_layers)])

    def forward(self, time, lab, value, unit=None, value_mask=None, length=None,
                cat_type=None, cat_pred_mask=None, cat_value_raw=None):
        x, cat_original_emb = self.embed(
            time, lab, value, unit, value_mask, cat_type, cat_pred_mask, cat_value_raw
        )
        key_padding_mask = None
        if length is not None:
            key_padding_mask = torch.zeros(x.size(0), x.size(1), device=x.device, dtype=torch.bool)
            for i in range(x.size(0)):
                key_padding_mask[i, length[i] + 1:] = True  # +1 for CLS token
        for layer in self.layers:
            x = layer(x, key_padding_mask)
        return x, key_padding_mask, cat_original_emb


class BertForPretraining(nn.Module):
    def __init__(self, config: BertConfig, cat_loss_weight=0.2):
        super().__init__()
        self.bert = BertModel(config)
        self.mlm_head = nn.Linear(config.hidden_size, 10)
        self.cat_loss_weight = float(cat_loss_weight)

        # Prediction head: project transformer hidden state back to embedding space
        # Needed because hidden state has fused time + class + context info,
        # which is in a different space from the pure feature name embedding.
        hs = config.hidden_size
        self.cat_pred_head = nn.Sequential(
            nn.Linear(hs, hs),
            nn.GELU(),
            nn.Linear(hs, hs),
        )

    def forward(self, time, lab, value, unit=None,
                value_mask=None, length=None,
                cat_type=None, cat_pred_mask=None,
                cat_value_raw=None, **kwargs):

        hidden, key_padding_mask, cat_original_emb = self.bert(
            time, lab, value, unit,
            value_mask, length,
            cat_type, cat_pred_mask, cat_value_raw
        )
        hidden = hidden[:, 1:]  # Remove CLS token

        # Numerical MLM loss (unchanged)
        if value_mask is not None and value_mask.any():
            value_label = value[value_mask]
            masked_hidden = hidden[value_mask].reshape(-1, hidden.size(-1))
            value_logits = self.mlm_head(masked_hidden)
            value_loss = F.cross_entropy(value_logits, value_label)
        else:
            value_logits = hidden.new_zeros((0, 10))
            value_loss = hidden.sum() * 0.0

        # Categorical cosine distance loss (new)
        cat_loss = hidden.sum() * 0.0
        if cat_pred_mask is not None and cat_original_emb is not None:
            cat_pred_mask_bool = cat_pred_mask.bool()
            if cat_pred_mask_bool.any():
                h_masked = hidden[cat_pred_mask_bool]
                e_star = self.cat_pred_head(h_masked)
                e_orig = cat_original_emb[cat_pred_mask_bool]
                cat_loss = 1 - F.cosine_similarity(e_star, e_orig, dim=-1).mean()

        loss = value_loss + self.cat_loss_weight * cat_loss
        return loss, value_logits, cat_loss


class BertForClassification(nn.Module):
    def __init__(self, config: BertConfig, output_dim=1, pooling: str = "cls_mean"):
        super().__init__()
        self.bert = BertModel(config)
        self.dropout = nn.Dropout(config.dropout)
        self.pooling = pooling
        hs = config.hidden_size
        if pooling == "cls_mean":
            self.proj = nn.Linear(hs * 2, hs)
        self.classification_head = nn.Linear(hs, output_dim)

    def _pool(self, hidden, key_padding_mask):
        cls_token = hidden[:, 0]
        seq = hidden[:, 1:]
        if key_padding_mask is not None:
            seq_mask = ~key_padding_mask[:, 1:]
        else:
            seq_mask = torch.ones(seq.size(0), seq.size(1), device=seq.device, dtype=torch.bool)

        if self.pooling == "cls":
            return cls_token
        elif self.pooling == "mean":
            masked = seq * seq_mask.unsqueeze(-1)
            return masked.sum(dim=1) / seq_mask.sum(dim=1, keepdim=True).clamp_min(1e-8)
        elif self.pooling == "cls_mean":
            masked = seq * seq_mask.unsqueeze(-1)
            mean_pool = masked.sum(dim=1) / seq_mask.sum(dim=1, keepdim=True).clamp_min(1e-8)
            return self.proj(torch.cat([cls_token, mean_pool], dim=-1))
        else:
            return cls_token

    def forward(self, time, lab, value, unit=None, length=None, **kwargs):
        hidden, key_padding_mask, _ = self.bert(time, lab, value, unit, length=length)
        pooled = self._pool(hidden, key_padding_mask)
        logits = self.classification_head(self.dropout(pooled))
        return logits
