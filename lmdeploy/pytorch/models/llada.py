# Copyright (c) OpenMMLab. All rights reserved.

import math
import os
from collections.abc import Iterable
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers.configuration_utils import PretrainedConfig

from lmdeploy.pytorch.model_inputs import StepContext, StepContextManager
from lmdeploy.pytorch.nn import (
    ApplyRotaryEmb,
    Attention,
    FlashAttention,
    RMSNorm,
    SiluAndMul,
    build_rotary_embedding_from_config,
)
from lmdeploy.pytorch.nn.linear import (
    build_down_linear,
    build_gateup_linear,
    build_o_proj,
    build_qkv_proj,
    build_rowwise_linear,
)
from lmdeploy.pytorch.weight_loader.model_weight_loader import load_weight

from .utils.cudagraph import CudaGraphMixin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class LLaDAExactRotaryEmbedding(nn.Module):
    """RoPE used by LLaDA's full-window sampler."""

    def __init__(self, config: PretrainedConfig, device: torch.device = None):
        super().__init__()
        head_dim = getattr(config, 'head_dim', config.hidden_size // config.num_attention_heads)
        rope_theta = getattr(config, 'rope_theta', 10000.0)
        self.rope_full_precision = bool(getattr(config, 'rope_full_precision', True))
        inv_freq = 1.0 / (rope_theta**(torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
        self.register_buffer('inv_freq', inv_freq, persistent=False)

    def forward(self, position_ids: torch.LongTensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        work_dtype = torch.float32 if self.rope_full_precision else dtype
        with torch.autocast(position_ids.device.type, enabled=False):
            freqs = torch.einsum('bt,d->btd', position_ids.float(), self.inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()
        return cos.to(dtype=work_dtype), sin.to(dtype=work_dtype)


class LLaDAExactAttention(nn.Module):
    """Full-window bidirectional LLaDA attention with LMDeploy packed linear modules."""

    _VARLEN_FALLBACK_WARNED = False

    def __init__(self, config: PretrainedConfig, dtype: torch.dtype = None, device: torch.device = None):
        super().__init__()
        quantization_config = getattr(config, 'quantization_config', None)
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.hidden_size = config.hidden_size
        self.head_dim = getattr(config, 'head_dim', self.hidden_size // self.num_heads)
        num_replicate_kv_heads = getattr(config, 'num_replicate_key_value_heads', 1)

        self.qkv_proj = build_qkv_proj(self.hidden_size,
                                       num_q_heads=self.num_heads,
                                       num_kv_heads=self.num_key_value_heads,
                                       head_size=self.head_dim,
                                       bias=config.attention_bias,
                                       quant_config=quantization_config,
                                       dtype=dtype,
                                       device=device,
                                       is_tp=True,
                                       num_replicate_kv_heads=num_replicate_kv_heads)
        self.o_proj = build_o_proj(self.num_heads * self.head_dim,
                                   self.hidden_size,
                                   bias=config.attention_bias,
                                   quant_config=quantization_config,
                                   dtype=dtype,
                                   device=device,
                                   is_tp=True)
        self.use_varlen_flash = os.environ.get('LLADA_LMDEPLOY_VARLEN_FLASH', '0') == '1'
        self.varlen_flash = None
        if self.use_varlen_flash:
            self.varlen_flash = FlashAttention(self.num_heads,
                                               self.head_dim,
                                               num_kv_heads=self.num_key_value_heads,
                                               causal=False)

    @staticmethod
    def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        rope_dtype = cos.dtype
        x_rope = x.to(rope_dtype) if x.dtype != rope_dtype else x
        x_rope = (x_rope * cos[:, :, None, :]) + (_rotate_half(x_rope) * sin[:, :, None, :])
        return x_rope.to(x.dtype)

    def _forward_varlen_flash(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        batch_size: int,
        seq_len: int,
    ) -> torch.Tensor:
        """Padding-free full-window attention with LMDeploy FlashAttention."""
        query_states = query_states.transpose(1, 2).contiguous()
        key_states = key_states.transpose(1, 2).contiguous()
        value_states = value_states.transpose(1, 2).contiguous()

        if attention_mask is None:
            q = query_states.reshape(batch_size * seq_len, self.num_heads, self.head_dim)
            k = key_states.reshape(batch_size * seq_len, self.num_key_value_heads, self.head_dim)
            v = value_states.reshape(batch_size * seq_len, self.num_key_value_heads, self.head_dim)
            seqlens = torch.full((batch_size,), seq_len, dtype=torch.int32, device=query_states.device)
            starts = torch.arange(batch_size, dtype=torch.int32, device=query_states.device) * seq_len
            max_seqlen = seq_len
            out = self.varlen_flash(
                q,
                k,
                v,
                q_start_loc=starts,
                q_seqlens=seqlens,
                kv_start_loc=starts,
                kv_seqlens=seqlens,
                max_q_seqlen=max_seqlen,
            )
            return self.o_proj(out.reshape(batch_size, seq_len, -1))

        valid = attention_mask.to(device=query_states.device, dtype=torch.bool)
        seqlens = valid.sum(dim=-1).to(torch.int32)
        nonempty = seqlens > 0
        if not bool(nonempty.any().item()):
            return query_states.new_zeros((batch_size, seq_len, self.hidden_size))
        # ACDiR training pads distributed counterfactual groups with dummy rows.
        # Varlen FlashAttention cannot represent a zero-length row, so skip those
        # rows in the packed call and leave their output zero; the caller masks
        # them out of the critic loss.
        seqlens_flash = seqlens[nonempty]
        starts = torch.nn.functional.pad(seqlens_flash.cumsum(0), (1, 0), value=0)[:-1]
        max_seqlen = int(seqlens_flash.max().item())

        q = query_states[valid]
        k = key_states[valid]
        v = value_states[valid]
        out = self.varlen_flash(
            q,
            k,
            v,
            q_start_loc=starts,
            q_seqlens=seqlens_flash,
            kv_start_loc=starts,
            kv_seqlens=seqlens_flash,
            max_q_seqlen=max_seqlen,
        )
        out = self.o_proj(out.reshape(out.shape[0], -1))
        padded = query_states.new_zeros((batch_size, seq_len, self.hidden_size))
        padded[valid] = out
        return padded

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ):
        """forward."""
        batch_size, seq_len, _ = hidden_states.shape
        qkv_states = self.qkv_proj(hidden_states).flatten(0, -2)
        query_states, key_states, value_states = self.qkv_proj.split_qkv(qkv_states)

        query_states = query_states.view(batch_size, seq_len, self.num_heads, self.head_dim)
        key_states = key_states.view(batch_size, seq_len, self.num_key_value_heads, self.head_dim)
        value_states = value_states.view(batch_size, seq_len, self.num_key_value_heads, self.head_dim)

        query_states = self._apply_rope(query_states, cos, sin).transpose(1, 2)
        key_states = self._apply_rope(key_states, cos, sin).transpose(1, 2)
        value_states = value_states.transpose(1, 2)

        if past_key_value is not None:
            past_key, past_value = past_key_value
            key_states = torch.cat((past_key, key_states), dim=-2)
            value_states = torch.cat((past_value, value_states), dim=-2)
        present = (key_states, value_states) if use_cache else None

        if self.use_varlen_flash and past_key_value is None and not use_cache:
            try:
                attn_output = self._forward_varlen_flash(
                    query_states,
                    key_states,
                    value_states,
                    attention_mask,
                    batch_size,
                    seq_len,
                )
                return attn_output, present
            except Exception as exc:
                if os.environ.get('LLADA_LMDEPLOY_VARLEN_STRICT', '0') == '1':
                    raise
                self.use_varlen_flash = False
                if not type(self)._VARLEN_FALLBACK_WARNED:
                    print(
                        "LLaDA varlen FlashAttention failed; falling back to SDPA. "
                        f"Set LLADA_LMDEPLOY_VARLEN_STRICT=1 to raise. error={exc}",
                        flush=True,
                    )
                    type(self)._VARLEN_FALLBACK_WARNED = True

        attn_bias = None
        if attention_mask is not None:
            attn_bias = attention_mask.to(dtype=query_states.dtype)[:, None, None, :]
            attn_bias = (1.0 - attn_bias) * torch.finfo(query_states.dtype).min

        attn_output = F.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=attn_bias,
            dropout_p=0.0,
            is_causal=False,
            enable_gqa=self.num_heads != self.num_key_value_heads,
        )
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        return self.o_proj(attn_output), present


class LLaDAExactDecoderLayer(nn.Module):
    """LLaDA decoder layer using LMDeploy fused norm/MLP modules and exact attention semantics."""

    def __init__(self,
                 config: PretrainedConfig,
                 layer_idx: int,
                 dtype: torch.dtype = None,
                 device: torch.device = None):
        super().__init__()
        self.layer_idx = layer_idx
        quantization_config = getattr(config, 'quantization_config', None)
        self.self_attn = LLaDAExactAttention(config, dtype=dtype, device=device)
        self.mlp = LLaDAMLP(config, dtype=dtype, device=device)
        self.input_layernorm = RMSNorm(config.hidden_size,
                                       config.rms_norm_eps,
                                       quant_config=quantization_config,
                                       dtype=dtype,
                                       device=device)
        self.post_attention_layernorm = RMSNorm(config.hidden_size,
                                                config.rms_norm_eps,
                                                quant_config=quantization_config,
                                                dtype=dtype,
                                                device=device)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ):
        """forward."""
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        hidden_states, present = self.self_attn(
            hidden_states=hidden_states,
            cos=cos,
            sin=sin,
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual, present


class LLaDAExactModel(nn.Module):
    """Full-window LLaDA model built from LMDeploy modules, without the DLLM scheduler."""

    def __init__(self, config: PretrainedConfig, dtype: torch.dtype = None, device: torch.device = None):
        super().__init__()
        self.config = config
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size,
                                         config.hidden_size,
                                         self.padding_idx,
                                         dtype=dtype,
                                         device=device)
        self.layers = nn.ModuleList([
            LLaDAExactDecoderLayer(config, layer_idx, dtype=dtype, device=device)
            for layer_idx in range(config.num_hidden_layers)
        ])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps, dtype=dtype, device=device)
        self.rotary_emb = LLaDAExactRotaryEmbedding(config, device=device)

    def _position_ids(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None):
        if attention_mask is None:
            return torch.arange(input_ids.shape[1], device=input_ids.device, dtype=torch.long)[None].expand(
                input_ids.shape[0], -1)
        position_ids = attention_mask.to(device=input_ids.device, dtype=torch.long).cumsum(-1) - 1
        position_ids.masked_fill_(attention_mask.to(device=input_ids.device) == 0, 0)
        return position_ids

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
        inputs_embeds: torch.FloatTensor | None = None,
    ):
        """forward."""
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        hidden_states = inputs_embeds
        if getattr(self.config, 'input_emb_norm', False):
            hidden_states = hidden_states * (self.config.hidden_size**0.5)

        if input_ids is None:
            input_ids = torch.empty(hidden_states.shape[:2], dtype=torch.long, device=hidden_states.device)
        if position_ids is None:
            if attention_mask is not None and attention_mask.shape[-1] != input_ids.shape[-1]:
                position_ids = self._position_ids(
                    torch.empty(
                        (input_ids.shape[0], attention_mask.shape[-1]),
                        dtype=torch.long,
                        device=input_ids.device,
                    ),
                    attention_mask,
                )[:, -input_ids.shape[-1]:]
            else:
                position_ids = self._position_ids(input_ids, attention_mask)
        elif position_ids.dim() == 1:
            position_ids = position_ids.unsqueeze(0).expand(input_ids.shape[0], -1)
        cos, sin = self.rotary_emb(position_ids, hidden_states.dtype)

        residual = None
        presents = [] if use_cache else None
        for decoder_layer in self.layers:
            layer_idx = decoder_layer.layer_idx
            past_key_value = None if past_key_values is None else past_key_values[layer_idx]
            hidden_states, residual, present = decoder_layer(
                hidden_states,
                cos=cos,
                sin=sin,
                attention_mask=attention_mask,
                residual=residual,
                past_key_value=past_key_value,
                use_cache=use_cache,
            )
            if use_cache:
                presents.append(present)

        hidden_states, _ = self.norm(hidden_states, residual)
        if use_cache:
            return SimpleNamespace(last_hidden_state=hidden_states, past_key_values=tuple(presents))
        return hidden_states

    def get_input_embeddings(self):
        """Get input embeddings."""
        return self.embed_tokens


class LLaDAExactForCausalLM(nn.Module):
    """Exact LLaDA full-window forward using LMDeploy model building blocks."""

    packed_modules_mapping = {
        'qkv_proj': [
            'q_proj',
            'k_proj',
            'v_proj',
        ],
        'gate_up_proj': [
            'ff_proj',
            'up_proj',
        ],
    }

    def __init__(self, config: PretrainedConfig, dtype: torch.dtype = None, device: torch.device = None):
        super().__init__()
        self.config = config
        self.model = LLaDAExactModel(config, dtype=dtype, device=device)
        self.lm_head = build_rowwise_linear(config.hidden_size,
                                            config.vocab_size,
                                            bias=False,
                                            dtype=dtype,
                                            device=device)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
        allow_kv_cache: bool = False,
        inputs_embeds: torch.Tensor = None,
        logits_slice: tuple[int, int] | None = None,
        logits_indices: torch.Tensor | None = None,
        skip_logits: bool = False,
        output_hidden_states: bool = False,
        output_last_hidden_state: bool = False,
        **kwargs,
    ):
        """Model forward compatible with networks.llada_generate.generate."""
        if past_key_values is not None and not allow_kv_cache:
            raise AssertionError("LLaDAExactForCausalLM KV cache is only for the approximate block-cache fast mode.")
        model_outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            inputs_embeds=inputs_embeds,
        )
        if use_cache:
            full_hidden_states = model_outputs.last_hidden_state
            past_key_values = model_outputs.past_key_values
        else:
            full_hidden_states = model_outputs
            past_key_values = None
        hidden_states_out = (full_hidden_states,) if (output_hidden_states or output_last_hidden_state) else None
        if skip_logits:
            return SimpleNamespace(logits=None, past_key_values=past_key_values, hidden_states=hidden_states_out)
        logits_hidden_states = full_hidden_states
        if logits_slice is not None:
            start, end = logits_slice
            logits_hidden_states = full_hidden_states[:, start:end, :]
        elif logits_indices is not None:
            if logits_indices.dim() == 1:
                logits_indices = logits_indices.unsqueeze(0)
            logits_indices = logits_indices.to(device=full_hidden_states.device, dtype=torch.long)
            if logits_indices.shape[0] == 1 and full_hidden_states.shape[0] > 1:
                logits_indices = logits_indices.expand(full_hidden_states.shape[0], -1)
            logits_hidden_states = torch.gather(
                full_hidden_states,
                dim=1,
                index=logits_indices.unsqueeze(-1).expand(-1, -1, full_hidden_states.shape[-1]),
            )
        logits = self.get_logits(logits_hidden_states)
        return SimpleNamespace(logits=logits, past_key_values=past_key_values, hidden_states=hidden_states_out)

    def get_logits(self, hidden_states: torch.Tensor):
        """Compute logits of the model output."""
        logits = self.lm_head(hidden_states)
        if getattr(self.config, 'scale_logits', False):
            logits.mul_(1 / math.sqrt(self.config.hidden_size))
        return logits

    def update_weights(self):
        """Update weights."""
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def get_input_embeddings(self):
        """Get input embeddings."""
        return self.model.get_input_embeddings()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        """Load weights from the original LLaDA checkpoint."""
        return LLaDAForCausalLM.load_weights(self, weights)


class LLaDAAttention(nn.Module):
    """LLaDA attention using LMDeploy's block-DLLM attention kernels."""

    def __init__(self, config: PretrainedConfig, dtype: torch.dtype = None, device: torch.device = None):
        super().__init__()
        quantization_config = getattr(config, 'quantization_config', None)
        num_heads = config.num_attention_heads
        num_key_value_heads = config.num_key_value_heads
        hidden_size = config.hidden_size
        head_dim = getattr(config, 'head_dim', hidden_size // num_heads)
        num_replicate_kv_heads = getattr(config, 'num_replicate_key_value_heads', 1)

        self.qkv_proj = build_qkv_proj(hidden_size,
                                       num_q_heads=num_heads,
                                       num_kv_heads=num_key_value_heads,
                                       head_size=head_dim,
                                       bias=config.attention_bias,
                                       quant_config=quantization_config,
                                       dtype=dtype,
                                       device=device,
                                       num_replicate_kv_heads=num_replicate_kv_heads)

        self.apply_rotary_pos_emb = ApplyRotaryEmb()
        dllm_block_length = config.dllm_block_length
        self.attn_fwd = Attention(
            num_heads,
            head_dim,
            num_kv_heads=num_key_value_heads,
            v_head_size=head_dim,
            sliding_window=config.sliding_window,
            block_sparse_size=dllm_block_length,
            causal=True,
        )

        self.o_proj = build_o_proj(num_heads * head_dim,
                                   hidden_size,
                                   bias=config.attention_bias,
                                   quant_config=quantization_config,
                                   dtype=dtype,
                                   device=device,
                                   is_tp=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_pos_emb: tuple[torch.FloatTensor, torch.FloatTensor],
        past_key_value: tuple[torch.Tensor] | None = None,
        attn_metadata: Any = None,
    ):
        """Rewrite of LLaDA attention forward."""
        qkv_states = self.qkv_proj(hidden_states)
        qkv_states = qkv_states.flatten(0, -2)
        query_states, key_states, value_states = self.qkv_proj.split_qkv(qkv_states)

        cos, sin = rotary_pos_emb
        query_states, key_states = self.apply_rotary_pos_emb(
            query_states,
            key_states,
            cos,
            sin,
        )

        attn_output = self.attn_fwd(
            query_states,
            key_states,
            value_states,
            past_key_value[0],
            past_key_value[1],
            attn_metadata,
            k_scales_zeros=None if len(past_key_value) == 2 else past_key_value[2],
            v_scales_zeros=None if len(past_key_value) == 2 else past_key_value[3],
            inplace=True,
        )
        attn_output = attn_output.reshape(*hidden_states.shape[:-1], -1)
        return self.o_proj(attn_output)


class LLaDAMLP(nn.Module):
    """LLaDA SwiGLU-style MLP.

    The original weights are named `ff_proj`, `up_proj`, `ff_out` and compute
    `ff_out(silu(ff_proj(x)) * up_proj(x))`.
    """

    def __init__(self, config: PretrainedConfig, dtype: torch.dtype = None, device: torch.device = None):
        super().__init__()
        quantization_config = getattr(config, 'quantization_config', None)
        self.gate_up_proj = build_gateup_linear(
            config.hidden_size,
            [config.intermediate_size, config.intermediate_size],
            bias=False,
            dtype=dtype,
            device=device,
            quant_config=quantization_config,
            is_tp=True,
        )
        self.act_fn = SiluAndMul(inplace=True)
        self.down_proj = build_down_linear(config.intermediate_size,
                                           config.hidden_size,
                                           bias=False,
                                           quant_config=quantization_config,
                                           dtype=dtype,
                                           device=device,
                                           is_tp=True)

    def forward(self, x):
        """forward."""
        gate_up = self.gate_up_proj(x)
        act = self.act_fn(gate_up)
        return self.down_proj(act)


class LLaDADecoderLayer(nn.Module):
    """LLaDA decoder layer in LMDeploy module style."""

    def __init__(self,
                 config: PretrainedConfig,
                 layer_idx: int,
                 dtype: torch.dtype = None,
                 device: torch.device = None):
        super().__init__()
        self.layer_idx = layer_idx
        quantization_config = getattr(config, 'quantization_config', None)
        self.self_attn = LLaDAAttention(config, dtype=dtype, device=device)
        self.mlp = LLaDAMLP(config, dtype=dtype, device=device)
        self.input_layernorm = RMSNorm(config.hidden_size,
                                       config.rms_norm_eps,
                                       quant_config=quantization_config,
                                       dtype=dtype,
                                       device=device)
        self.post_attention_layernorm = RMSNorm(config.hidden_size,
                                                config.rms_norm_eps,
                                                quant_config=quantization_config,
                                                dtype=dtype,
                                                device=device)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_pos_emb: tuple[torch.FloatTensor, torch.FloatTensor],
        past_key_value: list[torch.FloatTensor] | None,
        residual: torch.Tensor | None = None,
        attn_metadata: Any = None,
    ):
        """forward."""
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            rotary_pos_emb=rotary_pos_emb,
            past_key_value=past_key_value,
            attn_metadata=attn_metadata,
        )
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class LLaDAModel(nn.Module):
    """LLaDA model rewritten for LMDeploy PyTorch engine."""

    def __init__(self, config: PretrainedConfig, dtype: torch.dtype = None, device: torch.device = None):
        super().__init__()
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size,
                                         config.hidden_size,
                                         self.padding_idx,
                                         dtype=dtype,
                                         device=device)
        self.layers = nn.ModuleList([
            LLaDADecoderLayer(config, layer_idx, dtype=dtype, device=device)
            for layer_idx in range(config.num_hidden_layers)
        ])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps, dtype=dtype, device=device)
        self.rotary_emb = build_rotary_embedding_from_config(config)

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: list[torch.FloatTensor] | None = None,
        attn_metadata: Any = None,
        inputs_embeds: torch.FloatTensor | None = None,
    ):
        """Rewrite of LLaDA forward."""
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        hidden_states = inputs_embeds

        cos, sin = self.rotary_emb(hidden_states, position_ids)
        cos, sin = cos[0], sin[0]
        rotary_pos_emb = (cos, sin)

        residual = None
        for idx, decoder_layer in enumerate(self.layers):
            past_key_value = past_key_values[idx]
            hidden_states, residual = decoder_layer(
                hidden_states,
                rotary_pos_emb=rotary_pos_emb,
                past_key_value=past_key_value,
                residual=residual,
                attn_metadata=attn_metadata,
            )

        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states

    def get_input_embeddings(self):
        """Get input embeddings."""
        return self.embed_tokens


class LLaDAForCausalLM(nn.Module, CudaGraphMixin):
    """LLaDA LMDeploy DLLM wrapper."""

    packed_modules_mapping = {
        'qkv_proj': [
            'q_proj',
            'k_proj',
            'v_proj',
        ],
        'gate_up_proj': [
            'ff_proj',
            'up_proj',
        ],
    }

    def __init__(self,
                 config: PretrainedConfig,
                 ctx_mgr: StepContextManager,
                 dtype: torch.dtype = None,
                 device: torch.device = None):
        super().__init__()
        self.config = config
        self.ctx_mgr = ctx_mgr
        config.dllm_block_length = ctx_mgr.build_ctx.dllm_config.block_length
        self.model = LLaDAModel(config, dtype=dtype, device=device)
        self.lm_head = build_rowwise_linear(config.hidden_size,
                                            config.vocab_size,
                                            bias=False,
                                            dtype=dtype,
                                            device=device)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: list[list[torch.Tensor]],
        attn_metadata: Any = None,
        inputs_embeds: torch.Tensor = None,
        **kwargs,
    ):
        """Model forward, return hidden states."""
        return self.model(
            input_ids=input_ids,
            position_ids=position_ids,
            past_key_values=past_key_values,
            attn_metadata=attn_metadata,
            inputs_embeds=inputs_embeds,
        )

    def get_logits(self, hidden_states: torch.Tensor):
        """Compute logits of the model output."""
        return self.lm_head(hidden_states)

    def update_weights(self):
        """Update weights."""
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def get_input_embeddings(self):
        """Get input embeddings."""
        return self.model.get_input_embeddings()

    def prepare_inputs_for_generation(
        self,
        past_key_values: list[list[torch.Tensor]],
        inputs_embeds: torch.Tensor | None = None,
        context: StepContext = None,
    ):
        """Prepare input."""
        input_ids = context.input_ids
        position_ids = context.position_ids
        attn_metadata = context.attn_metadata
        return dict(
            input_ids=input_ids,
            position_ids=position_ids,
            past_key_values=past_key_values,
            attn_metadata=attn_metadata,
            inputs_embeds=inputs_embeds,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        """Load weights from the original LLaDA checkpoint."""
        stacked_params_mapping = [
            ('.self_attn.qkv_proj.', '.q_proj.', 'q'),
            ('.self_attn.qkv_proj.', '.k_proj.', 'k'),
            ('.self_attn.qkv_proj.', '.v_proj.', 'v'),
            ('.mlp.gate_up_proj.', '.ff_proj.', 0),
            ('.mlp.gate_up_proj.', '.up_proj.', 1),
        ]
        params_dict = dict(self.named_parameters())
        for name, loaded_weight in weights:
            if 'rotary_emb.inv_freq' in name:
                continue
            if self.config.tie_word_embeddings and name == 'model.transformer.ff_out.weight':
                continue

            if name == 'model.transformer.wte.weight':
                name = 'model.embed_tokens.weight'
            elif name == 'model.transformer.ln_f.weight':
                name = 'model.norm.weight'
            elif name == 'model.transformer.ff_out.weight':
                name = 'lm_head.weight'
            else:
                name = name.replace('model.transformer.blocks.', 'model.layers.')
                name = name.replace('.attn_norm.', '.input_layernorm.')
                name = name.replace('.ff_norm.', '.post_attention_layernorm.')

                for param_name, weight_name, shard_id in stacked_params_mapping:
                    if weight_name not in name:
                        continue
                    name = name.replace(weight_name, param_name)
                    param = params_dict[name]
                    load_weight(param, loaded_weight, shard_id=shard_id)
                    break
                else:
                    name = name.replace('.attn_out.', '.self_attn.o_proj.')
                    name = name.replace('.ff_out.', '.mlp.down_proj.')
                    param = params_dict[name]
                    load_weight(param, loaded_weight)
                continue

            param = params_dict[name]
            load_weight(param, loaded_weight)
