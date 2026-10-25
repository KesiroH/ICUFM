import torch
import torch.nn as nn
import torch.nn.functional as F


class BertConfig:
    def __init__(self, embed_size=768, hidden_size=128, num_layers=2, num_heads=4, max_len=128, dropout=0.1, attn_dropout=0.0, use_time=True):
        self.embed_size = embed_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.max_len = max_len
        self.dropout = dropout
        self.attn_dropout = attn_dropout
        
        
        
        self.use_time = use_time


class Time2Vec(nn.Module):
    def __init__(self, out_features: int, activation=torch.sin):
        super(Time2Vec, self).__init__()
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
        self.mask_embedding = nn.Parameter(torch.empty(config.hidden_size))
        nn.init.normal_(self.mask_embedding, std=0.02)
        
        
        self.use_time = config.use_time
        self.time_embed = Time2Vec(config.hidden_size) if config.use_time else None
        self.lab_embed = nn.Linear(config.embed_size, config.hidden_size)
        self.value_embed = nn.Embedding(10, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.keep_ratio = keep_ratio

    def forward(self, time, lab, value, unit=None, value_mask=None,
                is_event=None, cat_type=None, cat_value_raw=None):
        if cat_value_raw is None:
            raise RuntimeError(
                "[BertEmbedding] cat_value_raw is required. "
                "The old is_event + value_text_embed pipeline is no longer supported. "
                "Ensure your dataloader provides cat_value_raw and cat_type fields."
            )
        if cat_type is None:
            raise RuntimeError(
                "[BertEmbedding] cat_type is required when cat_value_raw is provided."
            )

        time_emb = self.time_embed(time) if self.use_time else 0
        lab_emb = self.lab_embed(lab)

        value_emb = self.value_embed(value)

        cat_mask = (cat_type != 0)
        if cat_mask.any():
            value_emb = value_emb.clone()
            value_emb[cat_mask] = self.lab_embed(cat_value_raw[cat_mask])

        if value_mask is not None:
            mask_prob = torch.rand_like(value_mask, dtype=torch.float)
            mask_embedding_mask = (mask_prob >= self.keep_ratio * 2) & value_mask
            noise_mask = (mask_prob < self.keep_ratio) & value_mask
            value_emb[mask_embedding_mask] = self.mask_embedding
            noise = torch.randn_like(value_emb[noise_mask]) * 0.1
            value_emb[noise_mask] += noise

        x = time_emb + lab_emb + value_emb
        x = torch.cat([self.cls.unsqueeze(0).expand(x.size(0), 1, -1), x], dim=1)
        return self.dropout(x)


class BertEncoderLayer(nn.Module):
    def __init__(self, config: BertConfig, pre_norm: bool = False):
        super().__init__()
        self.attn = nn.MultiheadAttention(config.hidden_size, config.num_heads, batch_first=True, dropout=config.attn_dropout)
        self.norm1 = nn.LayerNorm(config.hidden_size)
        self.ff = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size * 2),
            nn.GELU(),
            nn.Linear(config.hidden_size * 2, config.hidden_size),
        )
        self.norm2 = nn.LayerNorm(config.hidden_size)
        self.pre_norm = pre_norm  

    def _sdpa_causal_attention(self, x):
        """Use fused causal SDPA with the existing MHA projection weights.

The causal mask is mathematically lower triangular without materializing
[B,H,L,L] attention weights. With left-aligned padding, real tokens cannot
attend to padding. Downstream masks discard padding/CLS outputs as required."""
        B, L, H = x.shape
        n_heads = self.attn.num_heads
        head_dim = H // n_heads
        qkv = F.linear(x, self.attn.in_proj_weight, self.attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, L, n_heads, head_dim).transpose(1, 2)
        k = k.view(B, L, n_heads, head_dim).transpose(1, 2)
        v = v.view(B, L, n_heads, head_dim).transpose(1, 2)
        dropout_p = self.attn.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, is_causal=True)
        out = out.transpose(1, 2).reshape(B, L, H)
        return self.attn.out_proj(out)

    def _attn_dispatch(self, x, key_padding_mask, attn_mask):
        if attn_mask == "causal":
            return self._sdpa_causal_attention(x)
        attn_output, _ = self.attn(x, x, x, key_padding_mask=key_padding_mask,
                                   attn_mask=attn_mask, need_weights=False)
        return attn_output

    def forward(self, x, key_padding_mask=None, attn_mask=None):
        if self.pre_norm:
            
            
            x = x + self._attn_dispatch(self.norm1(x), key_padding_mask, attn_mask)
            x = x + self.ff(self.norm2(x))
        else:
            x = self.norm1(x + self._attn_dispatch(x, key_padding_mask, attn_mask))
            x = self.norm2(x + self.ff(x))
        return x


class BertModel(nn.Module):
    def __init__(self, config: BertConfig, pre_norm: bool = False):
        super().__init__()
        self.embed = BertEmbedding(config)
        self.layers = nn.ModuleList(
            [BertEncoderLayer(config, pre_norm=pre_norm) for _ in range(config.num_layers)])
        self.pre_norm = pre_norm
        self.final_norm = nn.LayerNorm(config.hidden_size) if pre_norm else None

    def forward(self, time, lab, value, unit=None, value_mask=None, length=None,
                is_event=None, cat_type=None, cat_value_raw=None, attn_mask=None):
        """Apply bidirectional attention by default or lower-triangular causal SDPA.

In the causal path, CLS attends only to itself and is visible to later tokens;
left-aligned padding is already excluded from real-token attention."""
        x = self.embed(time, lab, value, unit, value_mask, is_event, cat_type, cat_value_raw)
        key_padding_mask = None
        if length is not None:
            key_padding_mask = torch.zeros(x.size(0), x.size(1), device=x.device, dtype=torch.bool)
            for i in range(x.size(0)):
                key_padding_mask[i, length[i] + 1:] = True  # +1 for CLS token
        if attn_mask is not None and attn_mask != "causal":
            raise ValueError(f"attn_mask supports only None or 'causal'; received: {attn_mask!r}")
        for layer in self.layers:
            x = layer(x, key_padding_mask, attn_mask=attn_mask)
        if self.final_norm is not None:
            x = self.final_norm(x)   
        return x, key_padding_mask


class BertForPretraining(nn.Module):
    def __init__(self, config: BertConfig):
        super().__init__()
        self.bert = BertModel(config)
        self.mlm_head = nn.Linear(config.hidden_size, 10)

    def forward(self, time, lab, value, unit=None, value_mask=None, length=None,
                is_event=None, cat_type=None, cat_value_raw=None, **kwargs):
        hidden = self.bert(time, lab, value, unit, value_mask, length,
                            is_event, cat_type, cat_value_raw)[0][:, 1:]
        if is_event is not None and value_mask is not None:
            numeric_mask = (~is_event) & value_mask[:, 1:]
        elif is_event is not None:
            numeric_mask = ~is_event[:, 1:]
        elif value_mask is not None:
            numeric_mask = value_mask[:, 1:]
        else:
            return torch.zeros(1), torch.zeros(1, 10)
        hidden = hidden[numeric_mask].reshape(-1, hidden.size(-1))
        logits = self.mlm_head(hidden)
        return torch.zeros(1), logits


def _masked_mean(x: torch.Tensor, mask: torch.Tensor):
    eps = 1e-8
    masked = x * mask.unsqueeze(-1)
    denom = mask.sum(dim=1, keepdim=True).clamp_min(eps)
    return masked.sum(dim=1) / denom


def _masked_max(x: torch.Tensor, mask: torch.Tensor):
    very_neg = torch.finfo(x.dtype).min
    x_masked = x.masked_fill(~mask.unsqueeze(-1).bool(), very_neg)
    return x_masked.max(dim=1).values


class AttentionPooler(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.query = nn.Parameter(torch.randn(hidden_size))
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        q = self.query.unsqueeze(0).unsqueeze(1)
        scores = torch.matmul(self.proj(self.norm(x)), q.transpose(-1, -2)).squeeze(-1)
        scores = scores.masked_fill(~mask.bool(), float('-inf'))
        attn = torch.softmax(scores, dim=1)
        pooled = (attn.unsqueeze(-1) * x).sum(dim=1)
        return pooled


class GRUSummarizer(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.gru = nn.GRU(hidden_size, hidden_size, batch_first=True)

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        lengths = mask.sum(dim=1).long()
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h_n = self.gru(packed)
        return h_n[-1]


class BertForClassification(nn.Module):
    def __init__(self, config: BertConfig, output_dim=1, pooling: str = "cls_mean"):
        super().__init__()
        self.bert = BertModel(config)
        self.dropout = nn.Dropout(config.dropout)
        self.pooling = pooling
        hs = config.hidden_size
        if pooling == "attn":
            self.attn_pool = AttentionPooler(hs)
            in_dim = hs
        elif pooling == "cls_mean":
            self.proj = nn.Linear(hs * 2, hs)
            in_dim = hs
        elif pooling == "gru":
            self.gru_sum = GRUSummarizer(hs)
            in_dim = hs
        else:
            in_dim = hs
        self.classification_head = nn.Linear(in_dim, output_dim)

    def _pool(self, hidden: torch.Tensor, attn_mask: torch.Tensor):
        cls_token = hidden[:, 0]
        seq = hidden[:, 1:]
        seq_mask = ~attn_mask[:, 1:] if attn_mask is not None \
                   else torch.ones(seq.size(0), seq.size(1), device=seq.device, dtype=torch.bool)

        if self.pooling == "cls":
            pooled = cls_token
        elif self.pooling == "mean":
            pooled = _masked_mean(seq, seq_mask)
        elif self.pooling == "max":
            pooled = _masked_max(seq, seq_mask)
        elif self.pooling == "attn":
            pooled = self.attn_pool(seq, seq_mask)
        elif self.pooling == "cls_mean":
            mean_pool = _masked_mean(seq, seq_mask)
            pooled = self.proj(torch.cat([cls_token, mean_pool], dim=-1))
        elif self.pooling == "gru":
            pooled = self.gru_sum(seq, seq_mask)
        else:
            raise ValueError(f"Unknown pooling: {self.pooling}")
        return pooled

    def forward(self, time, lab, value, unit=None, length=None, return_hiddens=False,
                is_event=None, cat_type=None, cat_value_raw=None, **kwargs):
        hidden, attn_mask = self.bert(time, lab, value, unit, length=length,
                                      is_event=is_event, cat_type=cat_type,
                                      cat_value_raw=cat_value_raw)
        pooled = self._pool(hidden, attn_mask)
        logits = self.classification_head(self.dropout(pooled))
        if return_hiddens:
            return logits, pooled
        return logits
