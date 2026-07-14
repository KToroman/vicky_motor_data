import attrs


@attrs.define
class TransformerOptions:
    max_sequence_length: int
    num_heads: int
    num_layers: int
    vocab_sz: int
    intermediate_dim: int
    hidden_dim: int
    dropout: float
    stride: int = 1


__all__ = ["TransformerOptions"]
