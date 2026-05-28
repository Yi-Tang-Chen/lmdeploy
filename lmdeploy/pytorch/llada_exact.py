# Copyright (c) OpenMMLab. All rights reserved.
"""Exact LLaDA runner for local ACDiR/LLaDA experiments.

This runner intentionally does not use LMDeploy's existing DLLM scheduler:
that scheduler relies on block KV reuse, which is not equivalent for LLaDA's
bidirectional diffusion sampler.  Instead, this provides a LMDeploy-side entry
point for the exact full-sequence sampler plus optional CUDA graph replay.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Sequence

import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer

from networks.modeling_llada import LLaDAModelLM


def _load_llada_generate():
    """Load the local LMDeploy-side LLaDA sampler without importing lmdeploy.__init__."""
    module_name = "lmdeploy_pytorch_llada_local"
    module = sys.modules.get(module_name)
    if module is not None:
        return module.generate
    sampler_path = Path(__file__).with_name("llada.py")
    spec = importlib.util.spec_from_file_location(module_name, sampler_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module.generate


llada_generate = _load_llada_generate()


def _resolve_dtype(dtype: str | torch.dtype) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    if dtype == "auto":
        return torch.bfloat16
    resolved = getattr(torch, dtype, None)
    if not isinstance(resolved, torch.dtype):
        raise ValueError(f"Unsupported dtype: {dtype}")
    return resolved


def _load_safetensors_direct(model: torch.nn.Module, model_path: str | Path, device: torch.device) -> None:
    model_path = Path(model_path)
    index_path = model_path / "model.safetensors.index.json"
    if index_path.exists():
        with index_path.open() as f:
            weight_map = json.load(f)["weight_map"]
        shard_to_names = defaultdict(list)
        for name, shard_name in weight_map.items():
            shard_to_names[model_path / shard_name].append(name)
    else:
        shard_to_names = {}
        for shard_path in sorted(model_path.glob("*.safetensors")):
            with safe_open(shard_path, framework="pt", device=str(device)) as f:
                shard_to_names[shard_path] = list(f.keys())

    tensors = dict(model.named_parameters())
    tensors.update(dict(model.named_buffers()))
    unexpected = []
    loaded = set()
    with torch.no_grad():
        for shard_path, names in shard_to_names.items():
            with safe_open(shard_path, framework="pt", device=str(device)) as f:
                for name in names:
                    target = tensors.get(name)
                    if target is None:
                        unexpected.append(name)
                        continue
                    value = f.get_tensor(name)
                    if tuple(value.shape) != tuple(target.shape):
                        raise RuntimeError(
                            f"Shape mismatch for {name}: checkpoint={tuple(value.shape)} model={tuple(target.shape)}"
                        )
                    target.copy_(value.to(device=target.device, dtype=target.dtype))
                    loaded.add(name)

    missing = [name for name in tensors if name not in loaded]
    if missing or unexpected:
        raise RuntimeError(
            f"Direct safetensors load mismatch: missing={missing[:8]} ({len(missing)} total), "
            f"unexpected={unexpected[:8]} ({len(unexpected)} total)"
        )


def _make_lmdeploy_llada_config(hf_config) -> SimpleNamespace:
    if hasattr(hf_config, "to_dict"):
        config_dict = hf_config.to_dict()
    else:
        config_dict = dict(getattr(hf_config, "__dict__", {}))
    cfg = SimpleNamespace(**config_dict)
    cfg.hidden_size = getattr(hf_config, "hidden_size", getattr(hf_config, "d_model"))
    cfg.num_hidden_layers = getattr(hf_config, "num_hidden_layers", getattr(hf_config, "n_layers"))
    cfg.num_attention_heads = getattr(hf_config, "num_attention_heads", getattr(hf_config, "n_heads"))
    cfg.num_key_value_heads = getattr(
        hf_config,
        "num_key_value_heads",
        getattr(hf_config, "n_kv_heads", cfg.num_attention_heads),
    )
    cfg.intermediate_size = getattr(hf_config, "intermediate_size", getattr(hf_config, "mlp_hidden_size"))
    cfg.head_dim = cfg.hidden_size // cfg.num_attention_heads
    cfg.rms_norm_eps = getattr(hf_config, "rms_norm_eps", 1e-5)
    cfg.attention_bias = bool(
        getattr(hf_config, "include_bias", False) or getattr(hf_config, "include_qkv_bias", False)
    )
    cfg.tie_word_embeddings = bool(getattr(hf_config, "weight_tying", False))
    cfg.max_position_embeddings = getattr(
        hf_config,
        "max_position_embeddings",
        getattr(hf_config, "max_sequence_length", 4096),
    )
    cfg.rope_theta = getattr(hf_config, "rope_theta", 10000.0)
    cfg.pad_token_id = getattr(hf_config, "pad_token_id", 126081)
    cfg.vocab_size = getattr(hf_config, "vocab_size")
    cfg.quantization_config = getattr(hf_config, "quantization_config", None)
    cfg.num_replicate_key_value_heads = getattr(hf_config, "num_replicate_key_value_heads", 1)
    cfg.sliding_window = -1
    return cfg


@dataclass
class LLaDAExactRunner:
    model: LLaDAModelLM
    tokenizer: AutoTokenizer
    device: torch.device
    dtype: torch.dtype = torch.bfloat16

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        *,
        device: str | torch.device = "cuda:0",
        dtype: str | torch.dtype = "bfloat16",
        backend: str | None = None,
    ) -> "LLaDAExactRunner":
        device = torch.device(device)
        if device.type == "cuda":
            torch.cuda.set_device(device)
            os.environ.setdefault("LLADA_INIT_DEVICE", str(device))
            os.environ.setdefault("LMDEPLOY_LOAD_SAFETENSORS_TO_DEVICE", "1")
        torch_dtype = _resolve_dtype(dtype)
        backend = backend or os.environ.get("LLADA_EXACT_BACKEND", "lmdeploy")
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        tokenizer.pad_token_id = 126081
        if backend == "lmdeploy":
            from lmdeploy.pytorch.models.llada import LLaDAExactForCausalLM
            from lmdeploy.pytorch.weight_loader.model_weight_loader import load_model_weights

            hf_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
            config = _make_lmdeploy_llada_config(hf_config)
            model = LLaDAExactForCausalLM(config, dtype=torch_dtype, device=device)
            load_model_weights(model, model_path, device=device)
        elif device.type == "cuda" and os.environ.get("LLADA_EXACT_DIRECT_SAFETENSORS", "1") != "0":
            config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
            if not hasattr(config, "use_cache"):
                config.use_cache = False
            default_dtype = torch.get_default_dtype()
            torch.set_default_dtype(torch_dtype)
            try:
                with torch.device(device):
                    model = LLaDAModelLM(config)
            finally:
                torch.set_default_dtype(default_dtype)
            _load_safetensors_direct(model, model_path, device)
        else:
            model = LLaDAModelLM.from_pretrained(
                pretrained_model_name_or_path=model_path,
                torch_dtype=torch_dtype,
                low_cpu_mem_usage=True,
                trust_remote_code=True,
            )
        model.eval().requires_grad_(False)
        if device.type != "cuda":
            model.to(device)
        return cls(model=model, tokenizer=tokenizer, device=device, dtype=torch_dtype)

    def build_prompts(self, prompts: Sequence[str]) -> list[str]:
        messages = [[{"role": "user", "content": prompt}] for prompt in prompts]
        return self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

    @torch.inference_mode()
    def generate(
        self,
        prompts: Sequence[str],
        *,
        steps: int = 256,
        gen_length: int = 512,
        block_length: int = 32,
        temperature: float = 0.0,
        lmdeploy_confidence_threshold: float = -1,
        lmdeploy_cuda_graph: bool = True,
        truncate_future_masks: bool = False,
        pad_to_multiple_of: int | None = None,
        fast_mode: str | None = None,
        future_blocks: int | None = None,
    ) -> list[str]:
        prompt_text = self.build_prompts(prompts)
        fast_mode = (fast_mode or os.environ.get("LLADA_LMDEPLOY_FAST_MODE", "full_window")).replace("-", "_").lower()
        if future_blocks is None:
            raw_future_blocks = os.environ.get("LLADA_LMDEPLOY_FUTURE_BLOCKS")
            if raw_future_blocks not in (None, ""):
                future_blocks = int(raw_future_blocks)
        dynamic_confidence_threshold = None
        if lmdeploy_confidence_threshold is not None and float(lmdeploy_confidence_threshold) >= 0:
            dynamic_confidence_threshold = float(lmdeploy_confidence_threshold)
        if truncate_future_masks and fast_mode in {"full", "full_window", "exact"}:
            fast_mode = "no_future"
        if fast_mode not in {
            "full",
            "full_window",
            "exact",
            "no_future",
            "truncate_future",
            "blockwise_no_future",
            "lookahead",
            "future_lookahead",
            "partial_future",
            "block_cache",
            "prefix_cache",
            "lmdeploy_cache",
        }:
            if not fast_mode.startswith("lookahead_"):
                raise ValueError(f"Unsupported LLADA_LMDEPLOY_FAST_MODE={fast_mode!r}")
        tokenizer_kwargs = {"return_tensors": "pt", "padding": True}
        if pad_to_multiple_of is not None and int(pad_to_multiple_of) > 0:
            tokenizer_kwargs["pad_to_multiple_of"] = int(pad_to_multiple_of)
        inputs = self.tokenizer(prompt_text, **tokenizer_kwargs)
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)
        mask_id = self.tokenizer.convert_tokens_to_ids("<|mdm_mask|>")
        if mask_id is None or mask_id < 0:
            mask_id = 126336

        with torch.autocast(
            device_type=self.device.type,
            enabled=self.device.type == "cuda",
            dtype=self.dtype,
        ):
            output_ids = llada_generate(
                self.model,
                input_ids,
                attention_mask=attention_mask,
                steps=steps,
                gen_length=gen_length,
                block_length=block_length,
                temperature=temperature,
                cfg_scale=0.0,
                remasking="low_confidence",
                mask_id=mask_id,
                truncate_future_masks=truncate_future_masks,
                cuda_graph=lmdeploy_cuda_graph,
                fast_mode=fast_mode,
                confidence_threshold=dynamic_confidence_threshold,
                future_blocks=future_blocks,
            )

        start = input_ids.shape[1]
        return self.tokenizer.batch_decode(output_ids[:, start:], skip_special_tokens=True)
