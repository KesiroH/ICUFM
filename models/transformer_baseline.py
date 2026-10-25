"""Pre-norm Transformer sequence-classification baseline for the current 48-hour window."""
from models.ehrfm import BertConfig, BertModel, BertForClassification

class TransformerForClassification(BertForClassification):
    """Bidirectional, pooled pre-norm Transformer trained from scratch.

It does not load pretrained weights and provides the same-architecture
no-pretraining comparison."""

    def __init__(self, config: BertConfig, output_dim=1, pooling: str = "cls_mean"):
        super().__init__(config, output_dim=output_dim, pooling=pooling)
        self.bert = BertModel(config, pre_norm=True)

