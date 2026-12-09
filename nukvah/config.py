"""Model configuration (plumbing, already written).

Shape legend used across the codebase:
    B  = batch size
    T  = sequence length (number of tokens in this forward call)
    S  = total sequence length seen so far (cache length, S >= T)
    D  = hidden size              (Qwen2.5-0.5B: 896)
    H  = number of query heads    (Qwen2.5-0.5B: 14)
    Hkv= number of key/value heads (Qwen2.5-0.5B: 2)   <- grouped-query attention
    Dh = head dim = D // H        (Qwen2.5-0.5B: 64)
    F  = MLP intermediate size    (Qwen2.5-0.5B: 4864)
    V  = vocab size               (Qwen2.5-0.5B: 151936)
"""

from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    max_position_embeddings: int
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    tie_word_embeddings: bool = True

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_hf(cls, hf_config) -> "ModelConfig":
        """Build from a transformers Qwen2Config (works on transformers 4.x and 5.x)."""
        theta = getattr(hf_config, "rope_theta", None)
        if theta is None:
            rope_params = getattr(hf_config, "rope_parameters", None) or {}
            theta = rope_params.get("rope_theta", 10_000.0)
        return cls(
            vocab_size=hf_config.vocab_size,
            hidden_size=hf_config.hidden_size,
            intermediate_size=hf_config.intermediate_size,
            num_hidden_layers=hf_config.num_hidden_layers,
            num_attention_heads=hf_config.num_attention_heads,
            num_key_value_heads=hf_config.num_key_value_heads,
            max_position_embeddings=hf_config.max_position_embeddings,
            rms_norm_eps=hf_config.rms_norm_eps,
            rope_theta=float(theta),
            tie_word_embeddings=bool(getattr(hf_config, "tie_word_embeddings", True)),
        )
