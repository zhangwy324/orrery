"""The canonical contracts every box's tests share, and the seed of the reference suite.

Each function builds a fresh instance. Published shapes cite their source.
"""

from orrery.common.contracts.workload import HuggingFaceModel


def tiny_dense_model() -> HuggingFaceModel:
    """A Llama-style dense model of about 10M parameters, small enough to train on any host."""
    return HuggingFaceModel(
        config={
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "hidden_size": 256,
            "intermediate_size": 1024,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "vocab_size": 32000,
            "max_position_embeddings": 1024,
            "rms_norm_eps": 1e-05,
            "rope_theta": 10000.0,
            "tie_word_embeddings": True,
        }
    )


def large_dense_model() -> HuggingFaceModel:
    """A 70B dense model, shaped as Meta-Llama-3-70B's published ``config.json``."""
    return HuggingFaceModel(
        config={
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "hidden_size": 8192,
            "intermediate_size": 28672,
            "num_hidden_layers": 80,
            "num_attention_heads": 64,
            "num_key_value_heads": 8,
            "vocab_size": 128256,
            "max_position_embeddings": 8192,
            "rms_norm_eps": 1e-05,
            "rope_theta": 500000.0,
            "tie_word_embeddings": False,
        }
    )


def moe_model() -> HuggingFaceModel:
    """A mixture-of-experts model, shaped as Mixtral-8x7B-v0.1's published ``config.json``:
    8 experts, 2 per token."""
    return HuggingFaceModel(
        config={
            "model_type": "mixtral",
            "architectures": ["MixtralForCausalLM"],
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "num_local_experts": 8,
            "num_experts_per_tok": 2,
            "vocab_size": 32000,
            "max_position_embeddings": 32768,
            "rms_norm_eps": 1e-05,
            "rope_theta": 1000000.0,
            "tie_word_embeddings": False,
        }
    )
