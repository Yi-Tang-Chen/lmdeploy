# Copyright (c) OpenMMLab. All rights reserved.
"""LLaDA-native generation utilities for the LMDeploy PyTorch backend.

The regular LMDeploy DLLM scheduler is optimized for block-causal diffusion
models.  LLaDA's public sampler is a full-window masked diffusion process, so
the acceleration path here keeps that sampler structure and uses LMDeploy-side
model rewrites, block-logit slicing, and optional CUDA graph replay.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class LLaDAGenerateConfig:
    """Configuration for LMDeploy-side LLaDA generation."""

    steps: int = 128
    gen_length: int = 128
    block_length: int = 64
    temperature: float = 0.0
    cfg_scale: float = 0.0
    remasking: str = "low_confidence"
    mask_id: int = 126336
    logits_eos_inf: bool = False
    confidence_eos_eot_inf: bool = False
    truncate_future_masks: bool = False
    cuda_graph: bool = False
    fast_mode: str = "full_window"
    future_blocks: int | None = None


def _cuda_graph_max_graphs() -> int:
    raw_value = os.environ.get("LLADA_CUDAGRAPH_MAX_GRAPHS", "16")
    try:
        return max(0, int(raw_value))
    except ValueError:
        return 16


class _CUDAGraphForward:
    """Replay a fixed-shape LLaDA full-window forward."""

    def __init__(
        self,
        model,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        logits_slice: tuple[int, int],
    ):
        if input_ids.device.type != "cuda":
            raise RuntimeError("CUDA graph LLaDA forward requires CUDA tensors.")
        self.model = model
        self.logits_slice = logits_slice
        self.static_input_ids = torch.empty_like(input_ids)
        self.static_attention_mask = None
        if attention_mask is not None:
            self.static_attention_mask = torch.empty_like(attention_mask)
        self.graph = torch.cuda.CUDAGraph()
        self.static_logits = None
        self._capture(input_ids, attention_mask)

    def _forward(self):
        return self.model(
            self.static_input_ids,
            attention_mask=self.static_attention_mask,
            logits_slice=self.logits_slice,
        ).logits

    def _capture(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None) -> None:
        self.static_input_ids.copy_(input_ids)
        if self.static_attention_mask is not None:
            self.static_attention_mask.copy_(attention_mask)

        stream = torch.cuda.Stream(device=input_ids.device)
        stream.wait_stream(torch.cuda.current_stream(device=input_ids.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.static_logits = self._forward()
        torch.cuda.current_stream(device=input_ids.device).wait_stream(stream)

        with torch.cuda.graph(self.graph):
            self.static_logits = self._forward()

    def __call__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None):
        self.static_input_ids.copy_(input_ids)
        if self.static_attention_mask is not None:
            self.static_attention_mask.copy_(attention_mask)
        self.graph.replay()
        return self.static_logits


def _forward_logits(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    logits_slice: tuple[int, int],
    *,
    cuda_graph: bool,
):
    # Varlen FlashAttention packs valid tokens with boolean indexing.  The
    # packed token count depends on attention_mask values, while this graph
    # cache is keyed by tensor shapes.  Keep CUDA graphs for all-valid batches,
    # but avoid replaying a graph captured with different padding lengths.
    if os.environ.get("LLADA_LMDEPLOY_VARLEN_FLASH", "0") == "1" and attention_mask is not None:
        cuda_graph = False
    if not cuda_graph or input_ids.device.type != "cuda":
        return model(input_ids, attention_mask=attention_mask, logits_slice=logits_slice).logits

    if getattr(model, "_llada_cuda_graph_failed", False):
        return model(input_ids, attention_mask=attention_mask, logits_slice=logits_slice).logits

    cache = getattr(model, "_llada_cuda_graph_cache", None)
    if cache is None:
        cache = {}
        setattr(model, "_llada_cuda_graph_cache", cache)

    mask_key = None
    if attention_mask is not None:
        mask_key = (tuple(attention_mask.shape), attention_mask.dtype)
    key = (
        tuple(input_ids.shape),
        input_ids.dtype,
        mask_key,
        tuple(logits_slice),
        torch.is_autocast_enabled("cuda"),
        torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None,
    )
    runner = cache.get(key)
    if runner is None:
        max_graphs = _cuda_graph_max_graphs()
        if max_graphs == 0 or len(cache) >= max_graphs:
            return model(input_ids, attention_mask=attention_mask, logits_slice=logits_slice).logits
        try:
            runner = _CUDAGraphForward(model, input_ids, attention_mask, logits_slice)
            cache[key] = runner
        except Exception:
            setattr(model, "_llada_cuda_graph_failed", True)
            return model(input_ids, attention_mask=attention_mask, logits_slice=logits_slice).logits
    return runner(input_ids, attention_mask)


def add_gumbel_noise(logits: torch.Tensor, temperature: float):
    """Apply Gumbel-Max noise in logit space."""
    if temperature == 0:
        return logits
    work_dtype = logits.dtype if logits.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float32
    eps = 1e-6 if work_dtype in (torch.float16, torch.bfloat16) else torch.finfo(work_dtype).tiny
    noise = torch.rand_like(logits, dtype=work_dtype).clamp_(min=eps, max=1.0 - eps)
    noise.log_().neg_()
    noise.log_().neg_()
    noise.mul_(float(temperature))
    noise.add_(logits.to(work_dtype))
    return noise


def get_num_transfer_tokens(mask_index: torch.Tensor, steps: int):
    """Precompute how many masked tokens are revealed at each denoise step."""
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps
    step_idx = torch.arange(steps, device=mask_index.device).unsqueeze(0)
    return base + (step_idx < remainder).to(torch.int64)


def _chosen_token_confidence(logits: torch.Tensor, token_ids: torch.Tensor):
    chosen_logits = torch.gather(logits, dim=-1, index=token_ids.unsqueeze(-1)).squeeze(-1)
    log_denom = torch.logsumexp(logits, dim=-1)
    return torch.exp((chosen_logits - log_denom).to(torch.float32)).to(logits.dtype)


def _fixed_count_transfer_index(confidence: torch.Tensor, num_transfer_tokens: torch.Tensor, step_idx: int):
    k_vals = num_transfer_tokens[:, step_idx]
    transfer_index = torch.zeros_like(confidence, dtype=torch.bool, device=confidence.device)
    if k_vals.numel() == 0:
        return transfer_index

    first_k = int(k_vals[0].item())
    if bool(torch.all(k_vals == first_k).item()):
        if first_k <= 0:
            return transfer_index
        _, select_index = torch.topk(confidence, k=first_k, dim=1)
        transfer_index.scatter_(1, select_index, True)
        return transfer_index

    for row in range(confidence.shape[0]):
        k = int(k_vals[row].item())
        if k <= 0:
            continue
        _, select_index = torch.topk(confidence[row], k=k)
        transfer_index[row, select_index] = True
    return transfer_index


def _dynamic_confidence_transfer_index(
    confidence: torch.Tensor,
    mask_index: torch.Tensor,
    threshold: float,
    num_transfer_tokens: torch.Tensor,
    step_idx: int,
):
    """SDAR-style dynamic reveal with the fixed schedule as a per-step floor."""
    k_vals = num_transfer_tokens[:, step_idx]
    transfer_index = torch.zeros_like(confidence, dtype=torch.bool, device=confidence.device)
    for row in range(confidence.shape[0]):
        if not bool(mask_index[row].any().item()):
            continue
        k = min(int(k_vals[row].item()), int(mask_index[row].sum().item()))
        if k <= 0:
            continue
        high_conf_mask = (confidence[row] >= threshold) & mask_index[row]
        if int(high_conf_mask.sum().item()) >= k:
            transfer_index[row] = high_conf_mask
            continue
        _, select_index = torch.topk(confidence[row], k=k)
        transfer_index[row, select_index] = True
    return transfer_index


def _make_full_attention_mask(
    attention_mask: torch.Tensor | None,
    batch_size: int,
    seq_len: int,
    device: torch.device,
):
    if attention_mask is None:
        return torch.ones((batch_size, seq_len), dtype=torch.long, device=device)
    return attention_mask.to(device)


def _model_forward(
    model,
    input_ids: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    past_key_values=None,
    use_cache: bool = False,
    skip_logits: bool = False,
):
    return model(
        input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        use_cache=use_cache,
        allow_kv_cache=True,
        skip_logits=skip_logits,
    )


@torch.inference_mode()
def _generate_block_cache(
    model,
    prompt: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    *,
    steps: int = 128,
    gen_length: int = 128,
    block_length: int = 64,
    temperature: float = 0.0,
    remasking: str = "low_confidence",
    mask_id: int = 126336,
    logits_eos_inf: bool = False,
    confidence_eos_eot_inf: bool = False,
    confidence_threshold: float | None = None,
):
    """LMDeploy-style block-cache sampler for LLaDA.

    This is the fast approximate path: completed prefix blocks are stored in
    KV cache and each active block denoises bidirectionally inside the block.
    It keeps LLaDA's fixed transfer schedule and confidence ranking, but it is
    not full-window equivalent because prefix states do not re-attend to the
    active block during the block's denoising steps.
    """
    device = prompt.device
    batch_size = prompt.shape[0]
    x = torch.full(
        (batch_size, prompt.shape[1] + gen_length),
        mask_id,
        dtype=torch.long,
        device=device,
    )
    x[:, :prompt.shape[1]] = prompt.clone()
    profile_enabled = os.environ.get("LLADA_LMDEPLOY_PROFILE", "0") == "1"
    profile_forwards = 0
    profile_revealed = 0
    profile_floor = 0

    prompt_attention_mask = _make_full_attention_mask(attention_mask, batch_size, prompt.shape[1], device)
    prompt_position_ids = prompt_attention_mask.to(device=device, dtype=torch.long).cumsum(-1) - 1
    prompt_position_ids.masked_fill_(prompt_attention_mask.to(device=device) == 0, 0)
    prompt_lengths = prompt_attention_mask.to(device=device, dtype=torch.long).sum(dim=-1)
    full_attention_mask = torch.cat(
        [
            prompt_attention_mask,
            torch.ones((batch_size, gen_length), dtype=prompt_attention_mask.dtype, device=device),
        ],
        dim=-1,
    )

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length
    assert steps % num_blocks == 0
    steps_per_block = steps // num_blocks

    prefix_len = prompt.shape[1]
    prefix_out = _model_forward(
        model,
        x[:, :prefix_len],
        attention_mask=full_attention_mask[:, :prefix_len],
        position_ids=prompt_position_ids,
        use_cache=True,
        skip_logits=True,
    )
    prefix_cache = prefix_out.past_key_values

    for block_idx in range(num_blocks):
        block_start = prompt.shape[1] + block_idx * block_length
        block_end = prompt.shape[1] + (block_idx + 1) * block_length
        active_attention_mask = full_attention_mask[:, :block_end]
        block_offsets = torch.arange(
            block_idx * block_length,
            (block_idx + 1) * block_length,
            device=device,
            dtype=torch.long,
        )
        block_position_ids = prompt_lengths[:, None] + block_offsets[None, :]
        block_mask_index = x[:, block_start:block_end] == mask_id
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps_per_block)

        for step_idx in range(steps_per_block):
            current_block_tokens = x[:, block_start:block_end]
            mask_index = current_block_tokens == mask_id
            if not mask_index.any():
                break
            logits = _model_forward(
                model,
                current_block_tokens,
                attention_mask=active_attention_mask,
                position_ids=block_position_ids,
                past_key_values=prefix_cache,
                use_cache=False,
            ).logits
            profile_forwards += 1

            if logits_eos_inf:
                logits[:, :, 126081] = -torch.inf

            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)

            if remasking == "low_confidence":
                logits_for_conf = logits
                if confidence_eos_eot_inf:
                    logits_for_conf = logits_for_conf.clone()
                    logits_for_conf[:, :, 126081] = -torch.inf
                    logits_for_conf[:, :, 126348] = -torch.inf
                x0_p = _chosen_token_confidence(logits_for_conf, x0)
            elif remasking == "random":
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            else:
                raise NotImplementedError(remasking)

            x0 = torch.where(mask_index, x0, current_block_tokens)
            confidence = torch.where(mask_index, x0_p, -torch.inf)
            if confidence_threshold is None or confidence_threshold < 0:
                transfer_index = _fixed_count_transfer_index(confidence, num_transfer_tokens, step_idx)
            else:
                transfer_index = _dynamic_confidence_transfer_index(
                    confidence,
                    mask_index,
                    confidence_threshold,
                    num_transfer_tokens,
                    step_idx,
                )
            if profile_enabled:
                profile_revealed += int(transfer_index.sum().item())
                profile_floor += int(num_transfer_tokens[:, step_idx].sum().item())
            x[:, block_start:block_end] = torch.where(transfer_index, x0, current_block_tokens)

        prefix_out = _model_forward(
            model,
            x[:, block_start:block_end],
            attention_mask=active_attention_mask,
            position_ids=block_position_ids,
            past_key_values=prefix_cache,
            use_cache=True,
            skip_logits=True,
        )
        prefix_cache = prefix_out.past_key_values

    if profile_enabled:
        scheduled_forwards = num_blocks * steps_per_block
        print(
            "[llada-profile] "
            f"fast_mode=block_cache threshold={confidence_threshold} "
            f"forwards={profile_forwards}/{scheduled_forwards} "
            f"revealed={profile_revealed} floor={profile_floor}",
            flush=True,
        )
    return x


@torch.inference_mode()
def generate(
    model,
    prompt: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    *,
    steps: int = 128,
    gen_length: int = 128,
    block_length: int = 64,
    temperature: float = 0.0,
    cfg_scale: float = 0.0,
    remasking: str = "low_confidence",
    mask_id: int = 126336,
    logits_eos_inf: bool = False,
    confidence_eos_eot_inf: bool = False,
    truncate_future_masks: bool = False,
    cuda_graph: bool = False,
    fast_mode: str = "full_window",
    confidence_threshold: float | None = None,
    future_blocks: int | None = None,
):
    """Generate with the LMDeploy-side LLaDA full-window sampler.

    This path keeps the original LLaDA fixed transfer schedule.  Acceleration
    comes from LMDeploy-side model modules, block-logit slicing, and CUDA graph
    replay rather than changing the reveal rule.
    """
    if cfg_scale > 0.0 and cuda_graph:
        cuda_graph = False
    fast_mode = (fast_mode or "full_window").replace("-", "_").lower()
    if future_blocks is not None and int(future_blocks) < 0:
        future_blocks = None
    if future_blocks is None:
        raw_future_blocks = os.environ.get("LLADA_LMDEPLOY_FUTURE_BLOCKS")
        if raw_future_blocks not in (None, ""):
            future_blocks = int(raw_future_blocks)
            if future_blocks < 0:
                future_blocks = None
    if fast_mode in {"no_future", "truncate_future", "blockwise_no_future"}:
        truncate_future_masks = True
        future_blocks = 0
        fast_mode = "full_window"
    elif fast_mode in {"lookahead", "future_lookahead", "partial_future"}:
        truncate_future_masks = True
        future_blocks = 2 if future_blocks is None else future_blocks
        fast_mode = "full_window"
    elif fast_mode.startswith("lookahead_"):
        truncate_future_masks = True
        future_blocks = int(fast_mode.rsplit("_", 1)[-1])
        fast_mode = "full_window"
    elif fast_mode in {"block_cache", "prefix_cache", "lmdeploy_cache"}:
        if cfg_scale > 0.0:
            raise ValueError("LLaDA block_cache fast mode does not support cfg_scale > 0.")
        return _generate_block_cache(
            model,
            prompt,
            attention_mask=attention_mask,
            steps=steps,
            gen_length=gen_length,
            block_length=block_length,
            temperature=temperature,
            remasking=remasking,
            mask_id=mask_id,
            logits_eos_inf=logits_eos_inf,
            confidence_eos_eot_inf=confidence_eos_eot_inf,
            confidence_threshold=confidence_threshold,
        )
    if fast_mode not in {"full", "full_window", "exact"}:
        raise ValueError(f"Unsupported LLaDA fast_mode: {fast_mode}")

    device = prompt.device
    batch_size = prompt.shape[0]
    x = torch.full(
        (batch_size, prompt.shape[1] + gen_length),
        mask_id,
        dtype=torch.long,
        device=device,
    )
    x[:, :prompt.shape[1]] = prompt.clone()
    profile_enabled = os.environ.get("LLADA_LMDEPLOY_PROFILE", "0") == "1"
    profile_forwards = 0
    profile_revealed = 0
    profile_floor = 0

    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
        if bool(torch.all(attention_mask == 1).item()):
            attention_mask = None
        else:
            attention_mask = torch.cat(
                [
                    attention_mask,
                    torch.ones((batch_size, gen_length), dtype=attention_mask.dtype, device=device),
                ],
                dim=-1,
            )

    prompt_index = x != mask_id

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length
    assert steps % num_blocks == 0
    steps_per_block = steps // num_blocks

    for block_idx in range(num_blocks):
        block_start = prompt.shape[1] + block_idx * block_length
        block_end = prompt.shape[1] + (block_idx + 1) * block_length
        if truncate_future_masks:
            keep_future_blocks = 0 if future_blocks is None else max(0, int(future_blocks))
            active_block_end = min(num_blocks, block_idx + 1 + keep_future_blocks)
            active_end = prompt.shape[1] + active_block_end * block_length
        else:
            active_end = x.shape[1]
        block_mask_index = x[:, block_start:block_end] == mask_id
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps_per_block)

        for step_idx in range(steps_per_block):
            mask_index = x[:, block_start:block_end] == mask_id
            if not mask_index.any():
                break

            x_active = x[:, :active_end] if truncate_future_masks else x
            attention_mask_active = None
            if attention_mask is not None:
                attention_mask_active = attention_mask[:, :active_end] if truncate_future_masks else attention_mask

            if cfg_scale > 0.0:
                prompt_index_active = prompt_index[:, :active_end] if truncate_future_masks else prompt_index
                un_x = x_active.clone()
                un_x[prompt_index_active] = mask_id
                x_model = torch.cat([x_active, un_x], dim=0)
                attention_model = None
                if attention_mask_active is not None:
                    attention_model = torch.cat([attention_mask_active, attention_mask_active], dim=0)
                logits = model(x_model, attention_mask=attention_model, logits_slice=(block_start, block_end)).logits
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                logits = _forward_logits(
                    model,
                    x_active,
                    attention_mask_active,
                    (block_start, block_end),
                    cuda_graph=cuda_graph,
                )
            profile_forwards += 1

            if logits_eos_inf:
                logits[:, :, 126081] = -torch.inf

            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)

            if remasking == "low_confidence":
                logits_for_conf = logits
                if confidence_eos_eot_inf:
                    logits_for_conf = logits_for_conf.clone()
                    logits_for_conf[:, :, 126081] = -torch.inf
                    logits_for_conf[:, :, 126348] = -torch.inf
                x0_p = _chosen_token_confidence(logits_for_conf, x0)
            elif remasking == "random":
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            else:
                raise NotImplementedError(remasking)

            current_block_tokens = x[:, block_start:block_end]
            x0 = torch.where(mask_index, x0, current_block_tokens)
            confidence = torch.where(mask_index, x0_p, -torch.inf)

            if confidence_threshold is None or confidence_threshold < 0:
                transfer_index = _fixed_count_transfer_index(confidence, num_transfer_tokens, step_idx)
            else:
                transfer_index = _dynamic_confidence_transfer_index(
                    confidence,
                    mask_index,
                    confidence_threshold,
                    num_transfer_tokens,
                    step_idx,
                )
            if profile_enabled:
                profile_revealed += int(transfer_index.sum().item())
                profile_floor += int(num_transfer_tokens[:, step_idx].sum().item())
            x[:, block_start:block_end] = torch.where(transfer_index, x0, current_block_tokens)

    if profile_enabled:
        scheduled_forwards = num_blocks * steps_per_block
        print(
            "[llada-profile] "
            f"fast_mode={fast_mode} truncate_future={truncate_future_masks} future_blocks={future_blocks} "
            f"threshold={confidence_threshold} "
            f"forwards={profile_forwards}/{scheduled_forwards} "
            f"revealed={profile_revealed} floor={profile_floor}",
            flush=True,
        )
    return x
