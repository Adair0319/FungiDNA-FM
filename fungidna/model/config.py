# Portions of this file are adapted from genomic-jamba (https://github.com/suzuki-2001/genomic-jamba), Copyright (c) 2025 Shosuke Suzuki, released under the MIT License. See THIRD_PARTY_NOTICES.md for the full license text.
from dataclasses import dataclass


@dataclass
class FungiDNAConfig:
    bpe_vocab_size: int = 4096
    nt_vocab_size: int = 10
    hidden_size: int = 768
    max_position_embeddings: int = 131072

    num_layers: int = 24
    mamba_per_attention: int = 3
    mamba_d_state: int = 128
    mamba_d_conv: int = 4
    mamba_expand: int = 2
    num_attention_heads: int = 12
    attention_head_dim: int = 64
    mlp_expand: int = 4
    layer_norm_eps: float = 1e-5
    dropout: float = 0.0

    rope_theta: float = 10000.0

    @property
    def num_mamba_layers(self) -> int:
        blocks = self.num_layers // (self.mamba_per_attention + 1)
        return blocks * self.mamba_per_attention

    @property
    def num_attention_layers(self) -> int:
        return self.num_layers // (self.mamba_per_attention + 1)

    @property
    def swiglu_intermediate(self) -> int:
        dim = int(self.hidden_size * self.mlp_expand * 2 / 3)
        return ((dim + 255) // 256) * 256
