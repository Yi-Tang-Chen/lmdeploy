# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

from .default import AutoModelConfigBuilder, DefaultModelConfigBuilder


class LLaDAModelConfigBuilder(AutoModelConfigBuilder):

    @classmethod
    def condition(cls, hf_config):
        """config."""
        return getattr(hf_config, 'model_type', None) == 'llada'

    @classmethod
    def build(cls, hf_config, model_path: str = None, **kwargs):
        """Build LMDeploy model config for LLaDA.

        LLaDA's HF config uses OLMo-style field names (`d_model`, `n_layers`,
        `n_heads`).  LMDeploy's default builders and model rewrites expect
        Llama-style names.  The remote LLaDA config exposes some of those names
        as read-only properties, so we create an LMDeploy-local config view
        rather than mutating the original HF object.
        """
        if hasattr(hf_config, 'to_dict'):
            config_dict = hf_config.to_dict()
        else:
            config_dict = dict(getattr(hf_config, '__dict__', {}))

        llada_config = SimpleNamespace(**config_dict)
        llada_config.hidden_size = getattr(hf_config, 'hidden_size', hf_config.d_model)
        llada_config.num_hidden_layers = getattr(hf_config, 'num_hidden_layers', hf_config.n_layers)
        llada_config.num_attention_heads = getattr(hf_config, 'num_attention_heads', hf_config.n_heads)
        llada_config.num_key_value_heads = getattr(
            hf_config,
            'num_key_value_heads',
            getattr(hf_config, 'n_kv_heads', hf_config.n_heads),
        )
        llada_config.intermediate_size = getattr(hf_config, 'intermediate_size', hf_config.mlp_hidden_size)
        llada_config.head_dim = llada_config.hidden_size // llada_config.num_attention_heads
        llada_config.rms_norm_eps = getattr(hf_config, 'rms_norm_eps', 1e-5)
        llada_config.attention_bias = bool(
            getattr(hf_config, 'include_bias', False) or getattr(hf_config, 'include_qkv_bias', False)
        )
        llada_config.tie_word_embeddings = bool(getattr(hf_config, 'weight_tying', False))
        llada_config.max_position_embeddings = getattr(
            hf_config,
            'max_position_embeddings',
            getattr(hf_config, 'max_sequence_length', 4096),
        )
        llada_config.rope_theta = getattr(hf_config, 'rope_theta', 10000.0)
        llada_config.use_sliding_window = False
        llada_config.sliding_window = -1

        cfg = DefaultModelConfigBuilder.build(llada_config, model_path, **kwargs)
        cfg.hf_config = llada_config
        cfg.llm_config = llada_config
        cfg.tie_word_embeddings = llada_config.tie_word_embeddings
        cfg.dllm_mask_token = int(getattr(llada_config, 'mask_token_id', 126336))
        cfg.dllm_block_length = getattr(llada_config, 'dllm_block_length', None)
        cfg.model_paradigm = 'dllm'
        return cfg
