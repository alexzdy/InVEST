#!/usr/bin/env python3
"""Minimal InVEST implementation for LLaVA-1.5.

InVEST constructs a sample-specific visual-evidence subspace from one
multimodal prefill, monitors evidence support through decoder depth, and
applies an event-triggered bounded minimum-norm repair inside that subspace.
The published configuration uses a 0.90 prompt quantile, alpha=0.15, and a
maximum update norm of 0.12. Cached decoding reuses the prompt geometry and
keeps only the terminal layer of each prompt-active support-loss episode.

The implementation is training-free, uses greedy decoding, performs no
auxiliary multimodal forward pass, and currently supports batch size one.
Call ``patch_llava_generate(model, tokenizer)`` before evaluation.
"""

from __future__ import annotations

import math
import types
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

try:
    from llava.constants import IMAGE_TOKEN_INDEX as LLAVA_IMAGE_TOKEN_INDEX
except Exception:
    LLAVA_IMAGE_TOKEN_INDEX = -200


# =============================================================================
# Frozen method configuration
# =============================================================================

METHOD_VERSION = "INVEST_PD_QUICK"
HYPOTHESIS_ID = "internal_visual_evidence_steering"

GC_ENABLE = True
GC_STEER = True
GC_GROUNDING_MODE = "semantic"
GC_SCOPE = "persistent"
GC_TRIGGER = "increase"
GC_BARRIER = "quantile"
GC_QUANTILE = 0.90
GC_REPAIR = "partial"
GC_ALPHA = 0.15
GC_MAX_DELTA_NORM = 0.12
GC_MAD_SCALE = 1.0
GC_RIDGE_SCALE = 1.0e-3
GC_CENTER_VISUAL = False
GC_NORMALIZE_VISUAL = False
GC_CANDIDATE_LAYERS: Optional[List[int]] = None
GC_VISION_PRIOR_SOURCE = "uniform"
GC_VISION_PRIOR_LAST_K = 1
GC_TOKENWISE_METRIC = True
GC_EPS = 1.0e-6
GC_DEBUG_PRINT = False
GC_TRACE_PATH = ""

# Keep the selective salience term second-order and divide its realized
# weight by sqrt(evidence rank).
SALIENCE_BETA_MAX = GC_ALPHA**2

# Decode-stage controls are derived from the published prefill constants rather
# than exposed as new knobs.  A decode layer may use at most
# cap*sqrt(alpha), one token may use at most cap across depth, and the whole
# continuation receives a cap*(1+log(t)) budget by step t.
GC_DECODE_STEER = True
GC_DECODE_RETENTION_FLOOR = math.sqrt(GC_ALPHA)
GC_DECODE_LAYER_CAP = (
    GC_MAX_DELTA_NORM * GC_DECODE_RETENTION_FLOOR
)
GC_DECODE_TOKEN_BUDGET = GC_MAX_DELTA_NORM

_GENERATE_CALL_INDEX = 0


# =============================================================================
# Generic model and tensor helpers
# =============================================================================

def _safe_normalize(
    x: torch.Tensor,
    dim: int = -1,
    eps: float = GC_EPS,
) -> torch.Tensor:
    return x / x.norm(dim=dim, keepdim=True).clamp_min(float(eps))


def _mad(
    values: torch.Tensor,
    dim: Optional[int] = None,
) -> torch.Tensor:
    if values.numel() == 0:
        return values.new_tensor(0.0)
    if dim is None:
        median = torch.median(values)
        return torch.median(torch.abs(values - median))
    median = torch.median(values, dim=dim, keepdim=True).values
    return torch.median(torch.abs(values - median), dim=dim).values


def _decode_token(tokenizer, token_id: Optional[int]) -> str:
    if tokenizer is None or token_id is None:
        return ""
    try:
        return tokenizer.decode(
            [int(token_id)],
            skip_special_tokens=False,
        )
    except Exception:
        return ""


def _get_eos_ids(model, tokenizer, eos_token_id=None) -> List[int]:
    if eos_token_id is not None:
        if isinstance(eos_token_id, (list, tuple)):
            return [int(item) for item in eos_token_id]
        return [int(eos_token_id)]
    if (
        tokenizer is not None
        and getattr(tokenizer, "eos_token_id", None) is not None
    ):
        return [int(tokenizer.eos_token_id)]
    generation_config = getattr(model, "generation_config", None)
    if generation_config is not None:
        configured = getattr(generation_config, "eos_token_id", None)
        if configured is not None:
            if isinstance(configured, (list, tuple)):
                return [int(item) for item in configured]
            return [int(configured)]
    return []


def _cache_len(past_key_values) -> int:
    if past_key_values is None:
        return 0
    if hasattr(past_key_values, "get_seq_length"):
        return int(past_key_values.get_seq_length())
    return int(past_key_values[0][0].shape[-2])


def _get_decoder_layers(model):
    candidate_paths = [
        ("model", "layers"),
        ("model", "model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("base_model", "model", "model", "layers"),
    ]
    for path in candidate_paths:
        value = model
        valid = True
        for name in path:
            if not hasattr(value, name):
                valid = False
                break
            value = getattr(value, name)
        if valid and value is not None:
            try:
                if len(value) > 0:
                    return value
            except Exception:
                pass
    raise RuntimeError("Cannot locate decoder layers.")


def _resolve_lm_head(model):
    for path in [
        ("lm_head",),
        ("language_model", "lm_head"),
        ("model", "lm_head"),
    ]:
        value = model
        valid = True
        for name in path:
            if not hasattr(value, name):
                valid = False
                break
            value = getattr(value, name)
        if valid and hasattr(value, "weight"):
            return value
    return None


def _resolve_final_norm(model):
    for path in [
        ("model", "norm"),
        ("model", "model", "norm"),
        ("language_model", "model", "norm"),
        ("base_model", "model", "model", "norm"),
    ]:
        value = model
        valid = True
        for name in path:
            if not hasattr(value, name):
                valid = False
                break
            value = getattr(value, name)
        if valid and value is not None:
            return value
    return None


def _apply_final_norm(
    norm_module,
    x: torch.Tensor,
) -> torch.Tensor:
    if norm_module is None:
        return x.float()
    try:
        weight = getattr(norm_module, "weight", None)
        target_dtype = weight.dtype if weight is not None else x.dtype
        return norm_module(x.to(dtype=target_dtype)).float()
    except Exception:
        # RMSNorm fallback for LLaMA-like decoder backbones.
        try:
            weight = norm_module.weight.float().to(x.device)
            eps = float(
                getattr(
                    norm_module,
                    "variance_epsilon",
                    getattr(norm_module, "eps", 1.0e-6),
                )
            )
            x_float = x.float()
            variance = x_float.square().mean(dim=-1, keepdim=True)
            return x_float * torch.rsqrt(variance + eps) * weight
        except Exception:
            return x.float()


def _extract_pre_hook_hidden(args, kwargs):
    if args and torch.is_tensor(args[0]):
        return args[0], True
    hidden_states = kwargs.get("hidden_states")
    if torch.is_tensor(hidden_states):
        return hidden_states, False
    return None, False


def _replace_pre_hook_hidden(
    args,
    kwargs,
    new_hidden: torch.Tensor,
    hidden_from_args: bool,
):
    if hidden_from_args:
        return (new_hidden,) + tuple(args[1:]), kwargs
    new_kwargs = dict(kwargs)
    new_kwargs["hidden_states"] = new_hidden
    return args, new_kwargs


def _transform_visual(visual: torch.Tensor) -> torch.Tensor:
    transformed = visual.float()
    if GC_CENTER_VISUAL:
        transformed = transformed - transformed.mean(
            dim=0,
            keepdim=True,
        )
    if GC_NORMALIZE_VISUAL:
        transformed = _safe_normalize(transformed, dim=-1)
    return transformed


def _valid_rows(
    hidden: torch.Tensor,
    indices: Sequence[int],
) -> List[int]:
    row_count = int(hidden.shape[0])
    return [
        int(index)
        for index in indices
        if 0 <= int(index) < row_count
    ]


# =============================================================================
# Multimodal prompt layout
# =============================================================================

def _find_image_span(
    input_ids: torch.Tensor,
    expanded_seq_len: int,
) -> Optional[Tuple[int, int]]:
    if (
        input_ids is None
        or input_ids.ndim != 2
        or int(input_ids.shape[0]) != 1
    ):
        return None
    ids = input_ids[0].detach()
    positions = (
        ids == int(LLAVA_IMAGE_TOKEN_INDEX)
    ).nonzero(as_tuple=False).flatten()
    if len(positions) == 0:
        return None
    image_position = int(positions[0].item())
    raw_length = int(ids.numel())
    placeholder_count = int(len(positions))
    visual_count = int(
        expanded_seq_len - raw_length + placeholder_count
    )
    if visual_count <= 0:
        return None
    start = image_position
    end = start + visual_count
    if start < 0 or end > expanded_seq_len or start >= end:
        return None
    return start, end


def _expanded_text_mapping(
    input_ids: torch.Tensor,
    expanded_seq_len: int,
    image_span: Tuple[int, int],
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    raw_length = int(input_ids.shape[1])
    image_start, image_end = image_span
    expansion_shift = (image_end - image_start) - 1
    all_text: List[Tuple[int, int]] = []
    after_image: List[Tuple[int, int]] = []
    for raw_index in range(raw_length):
        token_id = int(input_ids[0, raw_index].item())
        if token_id == int(LLAVA_IMAGE_TOKEN_INDEX):
            continue
        expanded_index = (
            raw_index
            if raw_index < image_start
            else raw_index + expansion_shift
        )
        if 0 <= expanded_index < expanded_seq_len:
            item = (int(expanded_index), int(token_id))
            all_text.append(item)
            if expanded_index >= image_end:
                after_image.append(item)
    return all_text, after_image


# =============================================================================
# Semantic grounding and token-specific closed-form ridge
# =============================================================================

def _double_center(scores: torch.Tensor) -> torch.Tensor:
    if scores.ndim != 2 or scores.numel() == 0:
        return scores
    return (
        scores
        - scores.mean(dim=1, keepdim=True)
        - scores.mean(dim=0, keepdim=True)
        + scores.mean()
    )


def _semantic_affinity(
    ctx: "GCContext",
    visual: torch.Tensor,
    token_ids: Sequence[int],
) -> Optional[torch.Tensor]:
    if ctx.lm_head is None or not token_ids:
        return None
    try:
        vocab_size = int(ctx.lm_head.weight.shape[0])
        valid_positions = [
            index
            for index, token_id in enumerate(token_ids)
            if 0 <= int(token_id) < vocab_size
        ]
        if not valid_positions:
            return None
        valid_ids = torch.tensor(
            [int(token_ids[index]) for index in valid_positions],
            device=ctx.lm_head.weight.device,
            dtype=torch.long,
        )
        token_rows = (
            ctx.lm_head.weight.index_select(0, valid_ids)
            .detach()
            .float()
            .to(visual.device)
        )
        visual_readout = _apply_final_norm(
            ctx.final_norm,
            visual,
        ).float()
        return token_rows @ visual_readout.transpose(0, 1)
    except Exception:
        return None


def _tokenwise_posteriors(
    ctx: "GCContext",
    visual: torch.Tensor,
    token_ids: Sequence[int],
    component_count: int,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    visual_count = int(visual.shape[0])
    uniform = torch.full(
        (component_count, visual_count),
        1.0 / max(visual_count, 1),
        device=visual.device,
        dtype=torch.float32,
    )
    posterior = uniform
    semantic_used = False

    scores = _semantic_affinity(ctx, visual, token_ids)
    if (
        scores is not None
        and scores.numel() > 0
        and int(scores.shape[0]) == component_count
    ):
        centered = _double_center(scores.float())
        raw_mad = _mad(centered, dim=1)
        robust_scale = (
            1.4826 * raw_mad
        ).clamp_min(float(GC_EPS))
        logits = (
            torch.log(uniform.clamp_min(float(GC_EPS)))
            + centered / robust_scale[:, None]
        )
        posterior = torch.softmax(logits, dim=1)
        semantic_used = bool(
            float(raw_mad.sum().detach().cpu()) > float(GC_EPS)
        )
        if not semantic_used:
            posterior = uniform

    posterior = posterior.float().clamp_min(float(GC_EPS))
    posterior = posterior / posterior.sum(
        dim=1,
        keepdim=True,
    ).clamp_min(float(GC_EPS))

    # Captured for the visual-read diagnostic. It does not create an
    # additional forward and does not alter the ridge solution.
    ctx.salience_visual_posterior = posterior.detach()

    # A uniform posterior yields omega=1 and recovers isotropic ridge.
    omega = float(visual_count) * posterior
    omega = omega / omega.mean(
        dim=1,
        keepdim=True,
    ).clamp_min(float(GC_EPS))

    entropy = -(
        posterior * torch.log(posterior)
    ).sum(dim=1)
    if component_count > 1:
        diversity = torch.std(
            posterior,
            dim=0,
            unbiased=False,
        ).mean()
    else:
        diversity = posterior.new_tensor(0.0)
    diagnostics = {
        "posterior_entropy": float(
            entropy.mean().detach().cpu()
        ),
        "posterior_effective_count": float(
            torch.exp(entropy).mean().detach().cpu()
        ),
        "posterior_max": float(
            posterior.max(dim=1).values.mean().detach().cpu()
        ),
        "posterior_min": float(
            posterior.min(dim=1).values.mean().detach().cpu()
        ),
        "metric_max": float(
            omega.max(dim=1).values.mean().detach().cpu()
        ),
        "metric_min": float(
            omega.min(dim=1).values.mean().detach().cpu()
        ),
        "semantic_used": float(1.0 if semantic_used else 0.0),
        "tokenwise_metric": True,
        "posterior_column_diversity": float(
            diversity.detach().cpu()
        ),
    }
    return omega, diagnostics


def _tokenwise_grounded_ridge_solve(
    visual: torch.Tensor,
    centered_instruction: torch.Tensor,
    omegas: torch.Tensor,
) -> Tuple[torch.Tensor, float]:
    gram = visual @ visual.transpose(0, 1)
    mean_diagonal = torch.diagonal(gram).mean().clamp_min(
        float(GC_EPS)
    )
    ridge_tensor = float(GC_RIDGE_SCALE) * mean_diagonal
    columns: List[torch.Tensor] = []
    for index in range(int(centered_instruction.shape[0])):
        omega = (
            omegas[index]
            .to(visual.device, dtype=torch.float32)
            .clamp_min(float(GC_EPS))
        )
        regularizer = ridge_tensor * torch.diag(
            omega.reciprocal()
        )
        right_hand_side = (
            visual @ centered_instruction[index].float()
        )[:, None]
        try:
            column = torch.linalg.solve(
                gram + regularizer,
                right_hand_side,
            )[:, 0]
        except Exception:
            fallback = (
                omegas.mean(dim=0)
                .to(visual.device, dtype=torch.float32)
                .clamp_min(float(GC_EPS))
            )
            column = torch.linalg.solve(
                gram
                + ridge_tensor
                * torch.diag(fallback.reciprocal()),
                right_hand_side,
            )[:, 0]
        columns.append(column)
    return (
        torch.stack(columns, dim=1),
        float(ridge_tensor.detach().cpu()),
    )


def _centered_instruction(
    instruction: torch.Tensor,
) -> torch.Tensor:
    normalized = _safe_normalize(
        instruction.float(),
        dim=-1,
    )
    return normalized - normalized.mean(dim=0, keepdim=True)


def _orth_basis(
    evidence: torch.Tensor,
) -> Tuple[Optional[torch.Tensor], int]:
    if evidence.numel() == 0:
        return None, 0
    try:
        left, singular_values, _ = torch.linalg.svd(
            evidence.float(),
            full_matrices=False,
        )
        if singular_values.numel() == 0:
            return None, 0
        tolerance = (
            singular_values.max()
            * max(evidence.shape)
            * torch.finfo(singular_values.dtype).eps
        )
        rank = int(
            (singular_values > tolerance).sum().detach().cpu()
        )
        if rank <= 0:
            return None, 0
        return left[:, :rank].contiguous(), rank
    except Exception:
        try:
            q_matrix, r_matrix = torch.linalg.qr(
                evidence.float(),
                mode="reduced",
            )
            diagonal = torch.abs(torch.diagonal(r_matrix))
            if diagonal.numel() == 0:
                return None, 0
            tolerance = (
                diagonal.max()
                * max(evidence.shape)
                * torch.finfo(diagonal.dtype).eps
            )
            rank = int(
                (diagonal > tolerance).sum().detach().cpu()
            )
            if rank <= 0:
                return None, 0
            return q_matrix[:, :rank].contiguous(), rank
        except Exception:
            return None, 0


def _normalized_columns(matrix: torch.Tensor) -> torch.Tensor:
    return matrix / matrix.norm(
        dim=0,
        keepdim=True,
    ).clamp_min(float(GC_EPS))


def _entropy(probability: torch.Tensor) -> torch.Tensor:
    return -(
        probability
        * torch.log(probability.clamp_min(float(GC_EPS)))
    ).sum()


def _barrier(
    values: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if values.numel() == 0:
        zero = values.new_tensor(0.0)
        return zero, zero
    sigma = _mad(values).clamp_min(float(GC_EPS))
    # The published configuration uses the quantile branch and q=0.90.
    try:
        tau = torch.quantile(values, float(GC_QUANTILE))
    except Exception:
        tau = values.mean()
    return tau, sigma


# =============================================================================
# Runtime state
# =============================================================================

@dataclass
class LayerGeometry:
    layer: int
    basis: torch.Tensor
    tau: float
    sigma: float
    dim: int
    fallback: str = ""
    salience_frame: Optional[torch.Tensor] = None
    salience_importance: Optional[torch.Tensor] = None
    salience_beta: float = 0.0


@dataclass
class TokenStats:
    previous_deficit: float = 0.0
    previous_normalized_deficit: float = 0.0
    running_max_deficit: float = 0.0
    cumulative_repair: float = 0.0
    active_layers: List[int] = field(default_factory=list)


class TraceWriter:
    """No-op trace with the same open/write/close lifecycle.

    The fixed configuration disables tracing, so retaining a filesystem
    writer would add dead code and obscure the inference logic.
    """

    def __init__(self, path: str):
        del path
        self.count = 0

    def write(self, row: Dict[str, Any]) -> None:
        del row

    def close(self) -> None:
        return None


class GCContext:
    def __init__(
        self,
        model,
        input_ids: torch.Tensor,
        images,
        tokenizer=None,
    ):
        self.model = model
        self.input_ids = input_ids
        self.images = images
        self.tokenizer = tokenizer
        self.enabled = bool(GC_ENABLE)
        self.handles: List[Any] = []

        self.image_span: Optional[Tuple[int, int]] = None
        self.visual_indices: List[int] = []
        self.instruction_indices: List[int] = []
        self.instruction_token_ids: List[int] = []
        self.prompt_target_index: Optional[int] = None

        # Shared visual-coordinate coefficients are solved once at the anchor
        # layer, then used to reconstruct a layer-local evidence basis.
        self.shared_A: Optional[torch.Tensor] = None
        self.shared_anchor_layer: Optional[int] = None
        self.shared_visual_count: Optional[int] = None
        self.geometries: Dict[int, LayerGeometry] = {}

        self.lm_head = _resolve_lm_head(model)
        self.final_norm = _resolve_final_norm(model)
        self.vision_prior = None
        self.vision_prior_source = "not_requested"
        self.salience_visual_posterior: Optional[torch.Tensor] = None
        self.grounding_diagnostics: Dict[str, Any] = {}

        self.call_index = 0
        self.generation_step = -1
        self.current_token_id: Optional[int] = None
        self.full_prefill_count = 0
        self.stats = TokenStats()

        # Decode statistics stay on device while layer hooks are active.
        # This avoids the per-layer CUDA synchronizations incurred by
        # converting scalar tensors to Python floats.  They are synchronized
        # only if an optional state_hook explicitly requests diagnostics.
        self.decode_previous_deficit: Optional[torch.Tensor] = None
        self.decode_current_repair: Optional[torch.Tensor] = None
        self.decode_total_repair: Optional[torch.Tensor] = None
        self.decode_current_interventions: Optional[torch.Tensor] = None
        self.decode_total_interventions: Optional[torch.Tensor] = None
        self.decode_forward_count = 0
        self.decode_retention = 1.0

        self.trace = TraceWriter(GC_TRACE_PATH)
        self.valid = False
        self.error = ""

    def reset_token(
        self,
        generation_step: int,
        token_id: Optional[int],
    ) -> None:
        self.generation_step = int(generation_step)
        self.current_token_id = (
            None if token_id is None else int(token_id)
        )
        self.stats = TokenStats()
        self.decode_previous_deficit = None
        self.decode_current_repair = None
        self.decode_current_interventions = None
        self.decode_retention = 1.0

    @staticmethod
    def _scalar(
        value: Optional[torch.Tensor],
    ) -> float:
        if not isinstance(value, torch.Tensor):
            return 0.0
        return float(value.detach().float().cpu())

    def aggregate(self) -> Dict[str, Any]:
        return {
            "gc_valid": bool(self.valid),
            "gc_error": str(self.error),
            "gc_grounding_mode": GC_GROUNDING_MODE,
            "gc_vision_prior_source": self.vision_prior_source,
            "gc_scope": GC_SCOPE,
            "gc_trigger": GC_TRIGGER,
            "gc_barrier": GC_BARRIER,
            "gc_repair": GC_REPAIR,
            "full_prefill_count": int(self.full_prefill_count),
            "active_layers": list(self.stats.active_layers),
            "active_layer_count": int(
                len(self.stats.active_layers)
            ),
            "cumulative_repair": float(
                self.stats.cumulative_repair
            ),
            "decode_steering": bool(GC_DECODE_STEER),
            "decode_forward_count": int(
                self.decode_forward_count
            ),
            "decode_retention": float(
                self.decode_retention
            ),
            "decode_current_repair": self._scalar(
                self.decode_current_repair
            ),
            "decode_total_repair": self._scalar(
                self.decode_total_repair
            ),
            "decode_current_interventions": int(
                round(
                    self._scalar(
                        self.decode_current_interventions
                    )
                )
            ),
            "decode_total_interventions": int(
                round(
                    self._scalar(
                        self.decode_total_interventions
                    )
                )
            ),
            "trace_record_count": int(self.trace.count),
            "method_version": METHOD_VERSION,
            **self.grounding_diagnostics,
        }


# =============================================================================
# Evidence geometry and query-conditioned salience direction
# =============================================================================

def _prepare_indices(
    ctx: GCContext,
    hidden_states: torch.Tensor,
) -> bool:
    if ctx.image_span is not None:
        return True
    if (
        hidden_states.ndim != 3
        or int(hidden_states.shape[0]) != 1
        or int(hidden_states.shape[1]) <= 1
    ):
        return False

    expanded_length = int(hidden_states.shape[1])
    span = _find_image_span(ctx.input_ids, expanded_length)
    if span is None:
        ctx.error = "cannot_infer_image_span"
        return False

    image_start, image_end = span
    all_text, after_image = _expanded_text_mapping(
        ctx.input_ids,
        expanded_length,
        span,
    )
    mapping = after_image if after_image else all_text
    target_index = expanded_length - 1
    mapping = [
        (index, token_id)
        for index, token_id in mapping
        if int(index) != int(target_index)
    ]
    if not mapping:
        mapping = [
            (index, token_id)
            for index, token_id in all_text
            if int(index) != int(target_index)
        ]

    if image_end - image_start < 2 or not mapping:
        ctx.error = "insufficient_visual_or_instruction_positions"
        return False

    ctx.image_span = span
    ctx.visual_indices = list(
        range(int(image_start), int(image_end))
    )
    ctx.instruction_indices = [
        int(index) for index, _ in mapping
    ]
    ctx.instruction_token_ids = [
        int(token_id) for _, token_id in mapping
    ]
    ctx.prompt_target_index = int(target_index)
    ctx.valid = True
    return True


def _target_index(
    ctx: GCContext,
    hidden_states: torch.Tensor,
) -> int:
    if int(hidden_states.shape[1]) == 1:
        return 0
    if ctx.prompt_target_index is not None:
        return int(ctx.prompt_target_index)
    return int(hidden_states.shape[1] - 1)


def _attach_query_salience(
    ctx: GCContext,
    geometry: LayerGeometry,
    hidden_states: torch.Tensor,
    visual: torch.Tensor,
    instruction: torch.Tensor,
    centered_instruction: torch.Tensor,
) -> None:
    """Build query-conditioned salience with span/rank normalization.

    Any salience-side failure leaves the radial evidence geometry untouched.
    """

    try:
        if not isinstance(ctx.shared_A, torch.Tensor):
            return
        hidden = hidden_states[0].float()
        evidence = (
            visual.transpose(0, 1)
            @ ctx.shared_A.to(visual.device).float()
        )
        component_count = min(
            int(evidence.shape[1]),
            int(centered_instruction.shape[0]),
        )
        if component_count <= 1:
            return
        evidence = evidence[:, :component_count]
        centered = centered_instruction[:component_count]

        evidence_unit = _normalized_columns(evidence)
        centered_unit = centered / centered.norm(
            dim=1,
            keepdim=True,
        ).clamp_min(float(GC_EPS))
        grounded_cos2 = (
            evidence_unit.transpose(0, 1) * centered_unit
        ).sum(dim=1).square().clamp(0.0, 1.0)

        hidden_dimension = max(1, int(hidden.shape[-1]))
        visual_count = min(
            hidden_dimension - 1,
            int(visual.shape[0]),
        )
        grounded_null = grounded_cos2.new_tensor(
            float(visual_count) / float(hidden_dimension)
        ).clamp(0.0, 1.0 - float(GC_EPS))
        grounded_reliability = (
            (grounded_cos2 - grounded_null)
            / (1.0 - grounded_null).clamp_min(float(GC_EPS))
        ).clamp_min(0.0)

        query_index = _target_index(ctx, hidden_states)
        query = hidden[query_index]
        query_unit = query / query.norm().clamp_min(
            float(GC_EPS)
        )
        query_cos2 = (
            evidence_unit.transpose(0, 1) @ query_unit
        ).square().clamp(0.0, 1.0)
        query_null = query_cos2.new_tensor(
            1.0 / float(hidden_dimension)
        )
        query_relevance = (
            (query_cos2 - query_null)
            / (1.0 - query_null).clamp_min(float(GC_EPS))
        ).clamp_min(0.0)

        raw_importance = torch.sqrt(
            grounded_reliability * query_relevance
        )
        if (
            float(raw_importance.sum().detach().cpu())
            <= float(GC_EPS)
        ):
            importance = torch.full_like(
                raw_importance,
                1.0 / float(component_count),
            )
            concentration = raw_importance.new_tensor(0.0)
        else:
            importance = (
                raw_importance / raw_importance.sum()
            )
            importance_entropy = _entropy(importance)
            concentration = (
                1.0
                - importance_entropy
                / max(
                    math.log(float(component_count)),
                    float(GC_EPS),
                )
            ).clamp(0.0, 1.0)

        grounded_confidence = (
            importance * grounded_reliability
        ).sum().clamp(0.0, 1.0)
        query_confidence = (
            importance * query_relevance
        ).sum().clamp(0.0, 1.0)
        confidence = torch.sqrt(
            grounded_confidence * query_confidence
        )
        salience_beta = (
            float(SALIENCE_BETA_MAX)
            * concentration
            * confidence
        ).clamp(0.0, float(SALIENCE_BETA_MAX))

        # Compute the soft-frame diagnostic, while retaining the radial
        # support/barrier as the conservative intervention boundary.
        basis = geometry.basis.to(
            instruction.device
        ).float()
        full_coordinate = instruction @ basis
        full_support2 = full_coordinate.square().sum(dim=1)
        frame_coordinate = instruction @ evidence_unit
        frame_support2 = (
            frame_coordinate.square()
            * importance[None, :]
        ).sum(dim=1)
        soft_prompt_support = torch.sqrt(
            (1.0 - salience_beta) * full_support2
            + salience_beta * frame_support2
        ).clamp_min(0.0)
        _barrier(soft_prompt_support)

        # Project every frame column into span(Q), normalize valid columns,
        # and attenuate beta by 1/sqrt(rank(Q)).
        projected = basis @ (
            basis.transpose(0, 1) @ evidence_unit
        )
        norms = projected.norm(dim=0, keepdim=True)
        valid = norms > float(GC_EPS)
        contained_frame = torch.where(
            valid,
            projected / norms.clamp_min(float(GC_EPS)),
            torch.zeros_like(projected),
        )
        rank = max(1, int(geometry.basis.shape[1]))
        rank_scale = 1.0 / math.sqrt(float(rank))
        normalized_beta = float(
            salience_beta.detach().cpu()
        ) * rank_scale

        geometry.salience_frame = contained_frame.detach()
        geometry.salience_importance = importance.detach()
        geometry.salience_beta = normalized_beta

        posterior = ctx.salience_visual_posterior
        visual_read = None
        if (
            isinstance(posterior, torch.Tensor)
            and int(posterior.shape[0]) >= component_count
        ):
            visual_read = (
                importance.to(posterior.device)
                @ posterior[:component_count]
            )
            visual_read = visual_read / visual_read.sum().clamp_min(
                float(GC_EPS)
            )

        ctx.grounding_diagnostics.update(
            {
                "salience_enabled": True,
                # Record both pre- and post-rank-normalization weights.
                "salience_beta": float(
                    salience_beta.detach().cpu()
                ),
                "salience_importance_entropy": float(
                    _entropy(importance).detach().cpu()
                ),
                "salience_importance_max": float(
                    importance.max().detach().cpu()
                ),
                "salience_effective_instruction_count": float(
                    torch.exp(_entropy(importance)).detach().cpu()
                ),
                "salience_grounded_reliability_mean": float(
                    grounded_reliability.mean().detach().cpu()
                ),
                "salience_query_relevance_mean": float(
                    query_relevance.mean().detach().cpu()
                ),
                "salience_visual_read_entropy": (
                    None
                    if visual_read is None
                    else float(
                        _entropy(visual_read).detach().cpu()
                    )
                ),
                "salience_metric_deviation_bound": float(
                    SALIENCE_BETA_MAX
                ),
                "salience_direction_only_radial_barrier": True,
                "invest_enabled": True,
                "invest_explicit_span_projection": True,
                "invest_numerical_evidence_rank": rank,
                "invest_rank_scale": rank_scale,
                "invest_pre_rank_beta": float(
                    salience_beta.detach().cpu()
                ),
                "invest_beta": normalized_beta,
                "invest_valid_frame_fraction": float(
                    valid.float().mean().detach().cpu()
                ),
                "invest_frobenius_budget_bound": float(
                    GC_ALPHA
                )
                ** 2,
            }
        )
    except Exception as exc:
        ctx.grounding_diagnostics["salience_error"] = (
            f"{type(exc).__name__}"
        )


def _build_geometry(
    ctx: GCContext,
    layer_idx: int,
    hidden_states: torch.Tensor,
) -> Optional[LayerGeometry]:
    """Build radial evidence geometry and attach selective salience."""

    if not _prepare_indices(ctx, hidden_states):
        return None
    hidden = hidden_states[0].float()
    visual_indices = _valid_rows(
        hidden,
        ctx.visual_indices,
    )
    instruction_indices = _valid_rows(
        hidden,
        ctx.instruction_indices,
    )
    if len(visual_indices) < 2 or not instruction_indices:
        return None

    visual = _transform_visual(hidden[visual_indices])
    instruction = hidden[instruction_indices].float()
    centered_instruction = _centered_instruction(instruction)

    try:
        if ctx.shared_A is None:
            omegas, diagnostics = _tokenwise_posteriors(
                ctx,
                visual,
                ctx.instruction_token_ids,
                int(centered_instruction.shape[0]),
            )
            coefficients, ridge = (
                _tokenwise_grounded_ridge_solve(
                    visual,
                    centered_instruction,
                    omegas,
                )
            )
            ctx.shared_A = coefficients.detach()
            ctx.shared_anchor_layer = int(layer_idx)
            ctx.shared_visual_count = int(visual.shape[0])
            ctx.grounding_diagnostics = diagnostics
            ctx.grounding_diagnostics["ridge"] = float(ridge)
            ctx.grounding_diagnostics[
                "diagnostic_second_svd_omitted"
            ] = True

        if (
            ctx.shared_A is None
            or int(visual.shape[0])
            != int(ctx.shared_visual_count or -1)
        ):
            ctx.error = "visual_count_changed_after_anchor"
            return None

        evidence_set = (
            visual.transpose(0, 1)
            @ ctx.shared_A.to(visual.device)
        ).float()
        basis, rank = _orth_basis(evidence_set)
        if basis is None or rank <= 0:
            ctx.error = "degenerate_evidence_subspace"
            return None

        # Retain radial support and its prompt-derived barrier after attaching
        # the selective salience quantities.
        prompt_support = (
            instruction.float() @ basis
        ).norm(dim=1)
        tau, sigma = _barrier(prompt_support)
        geometry = LayerGeometry(
            layer=int(layer_idx),
            basis=basis.detach(),
            tau=float(tau.detach().cpu()),
            sigma=float(sigma.detach().cpu()),
            dim=int(rank),
        )

        _attach_query_salience(
            ctx=ctx,
            geometry=geometry,
            hidden_states=hidden_states,
            visual=visual,
            instruction=instruction,
            centered_instruction=centered_instruction,
        )

        # Explicitly retain the radial barrier if future refactoring adds
        # salience metric statistics inside _attach_query_salience.
        geometry.tau = float(tau.detach().cpu())
        geometry.sigma = float(sigma.detach().cpu())
        ctx.geometries[int(layer_idx)] = geometry
        return geometry
    except Exception as exc:
        ctx.error = (
            "geometry_build_failed:"
            f"{type(exc).__name__}"
        )
        return None


def _radial_support_direction(
    geometry: LayerGeometry,
    x: torch.Tensor,
) -> Tuple[float, float, float, float, torch.Tensor]:
    basis = geometry.basis.to(x.device)
    coordinates = x.float() @ basis
    support_tensor = coordinates.norm()
    raw_deficit = (
        x.new_tensor(float(geometry.tau)) - support_tensor
    ).clamp_min(0.0)
    projected = basis @ coordinates
    denominator = coordinates.norm().clamp_min(float(GC_EPS))
    if float(denominator.detach().cpu()) <= float(GC_EPS):
        fallback = basis.mean(dim=1)
        direction = fallback / fallback.norm().clamp_min(
            float(GC_EPS)
        )
    else:
        direction = projected / denominator
    deficit = float(raw_deficit.detach().cpu())
    normalized = deficit / max(
        float(geometry.sigma),
        float(GC_EPS),
    )
    return (
        float(support_tensor.detach().cpu()),
        float(geometry.tau),
        deficit,
        normalized,
        direction,
    )


def _support_direction(
    geometry: LayerGeometry,
    x: torch.Tensor,
) -> Tuple[float, float, float, float, torch.Tensor]:
    """Radial support plus a span-contained salience direction."""

    support, tau, deficit, normalized, c0_direction = (
        _radial_support_direction(geometry, x)
    )
    frame = geometry.salience_frame
    importance = geometry.salience_importance
    beta = float(geometry.salience_beta)
    if (
        not isinstance(frame, torch.Tensor)
        or not isinstance(importance, torch.Tensor)
        or beta <= float(GC_EPS)
    ):
        return (
            support,
            tau,
            deficit,
            normalized,
            c0_direction,
        )

    basis = geometry.basis.to(x.device).float()
    frame = frame.to(x.device).float()
    importance = importance.to(x.device).float()
    full_projection = basis @ (
        basis.transpose(0, 1) @ x.float()
    )
    frame_projection = frame @ (
        importance * (frame.transpose(0, 1) @ x.float())
    )
    mixed = (
        (1.0 - beta) * full_projection
        + beta * frame_projection
    )
    mixed_norm = mixed.norm()
    if float(mixed_norm.detach().cpu()) <= float(GC_EPS):
        direction = c0_direction
    else:
        direction = mixed / mixed_norm
    return support, tau, deficit, normalized, direction


def _decode_retention(generation_step: int) -> float:
    """Parameter-free temporal relaxation of the prompt support barrier."""

    step = max(1, int(generation_step))
    return max(
        float(GC_DECODE_RETENTION_FLOOR),
        1.0 / math.sqrt(float(step)),
    )


def _decode_sequence_budget(generation_step: int) -> float:
    """Slowly growing total trust region for the cached continuation."""

    step = max(1, int(generation_step))
    return float(GC_MAX_DELTA_NORM) * (
        1.0 + math.log(float(step))
    )


def _decode_support_direction_tensor(
    geometry: LayerGeometry,
    x: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Tensor-native support/direction without host synchronization."""

    basis = geometry.basis.to(x.device).float()
    x_float = x.float()
    coordinates = x_float @ basis
    support = coordinates.norm()
    projected = basis @ coordinates

    fallback = basis.mean(dim=1)
    fallback = fallback / fallback.norm().clamp_min(
        float(GC_EPS)
    )
    radial = projected / support.clamp_min(float(GC_EPS))
    c0_direction = torch.where(
        support > float(GC_EPS),
        radial,
        fallback,
    )

    frame = geometry.salience_frame
    importance = geometry.salience_importance
    beta = float(geometry.salience_beta)
    if (
        not isinstance(frame, torch.Tensor)
        or not isinstance(importance, torch.Tensor)
        or beta <= float(GC_EPS)
    ):
        return support, c0_direction

    frame = frame.to(x.device).float()
    importance = importance.to(x.device).float()
    # Reuse the radial projection computed above; recomputing Q(Q^T x)
    # would add two small kernels at every decoder layer and token.
    full_projection = projected
    frame_projection = frame @ (
        importance
        * (frame.transpose(0, 1) @ x_float)
    )
    mixed = (
        (1.0 - beta) * full_projection
        + beta * frame_projection
    )
    mixed_norm = mixed.norm()
    mixed_direction = mixed / mixed_norm.clamp_min(
        float(GC_EPS)
    )
    direction = torch.where(
        mixed_norm > float(GC_EPS),
        mixed_direction,
        c0_direction,
    )
    return support, direction


def _apply_decode_repair(
    ctx: GCContext,
    geometry: LayerGeometry,
    layer_idx: int,
    hidden_states: torch.Tensor,
    hidden_from_args: bool,
    args,
    kwargs,
):
    """Apply persistent decode repair under three nested trust regions.

    At token t and layer l, the local target is rho_t*tau_l.  The requested
    minimum-norm radial update is alpha times the positive support deficit,
    gated by the same across-depth increase trigger as prefill.  Its magnitude
    is then intersected with:

    * a derived per-layer cap ``Delta*sqrt(alpha)``;
    * the original cap ``Delta`` as a per-token depth budget; and
    * ``Delta*(1+log(t))`` as a continuation-wide budget.

    All scalar state remains on CUDA, so the decoder hook introduces no
    device-to-host synchronization.
    """

    target_index = _target_index(ctx, hidden_states)
    hidden = hidden_states[0].float()
    if (
        target_index < 0
        or target_index >= int(hidden.shape[0])
    ):
        return args, kwargs

    state = hidden[target_index]
    support, direction = _decode_support_direction_tensor(
        geometry,
        state,
    )
    retention = _decode_retention(ctx.generation_step)
    ctx.decode_retention = float(retention)
    target_tau = support.new_tensor(
        float(geometry.tau) * retention
    )
    deficit = (target_tau - support).clamp_min(0.0)

    zero = support.new_zeros(())
    previous = (
        ctx.decode_previous_deficit
        if isinstance(ctx.decode_previous_deficit, torch.Tensor)
        else zero
    )
    current_repair = (
        ctx.decode_current_repair
        if isinstance(ctx.decode_current_repair, torch.Tensor)
        else zero
    )
    total_repair = (
        ctx.decode_total_repair
        if isinstance(ctx.decode_total_repair, torch.Tensor)
        else zero
    )
    current_interventions = (
        ctx.decode_current_interventions
        if isinstance(
            ctx.decode_current_interventions,
            torch.Tensor,
        )
        else zero
    )
    total_interventions = (
        ctx.decode_total_interventions
        if isinstance(
            ctx.decode_total_interventions,
            torch.Tensor,
        )
        else zero
    )

    trigger = (
        deficit > previous + float(GC_EPS)
    ).to(dtype=deficit.dtype)
    requested = float(GC_ALPHA) * deficit * trigger
    requested = requested.clamp(
        min=0.0,
        max=float(GC_DECODE_LAYER_CAP),
    )
    token_remaining = (
        requested.new_tensor(float(GC_DECODE_TOKEN_BUDGET))
        - current_repair
    ).clamp_min(0.0)
    sequence_remaining = (
        requested.new_tensor(
            _decode_sequence_budget(ctx.generation_step)
        )
        - total_repair
    ).clamp_min(0.0)
    requested = torch.minimum(requested, token_remaining)
    requested = torch.minimum(
        requested,
        sequence_remaining,
    )

    delta = requested * direction.float()
    new_hidden = hidden_states.clone()
    new_hidden[:, target_index, :] = (
        new_hidden[:, target_index, :]
        + delta.to(
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )[None, :]
    )
    args, kwargs = _replace_pre_hook_hidden(
        args,
        kwargs,
        new_hidden,
        hidden_from_args,
    )

    intervention = (
        requested > float(GC_EPS)
    ).to(dtype=requested.dtype)
    ctx.decode_previous_deficit = deficit.detach()
    ctx.decode_current_repair = (
        current_repair + requested
    ).detach()
    ctx.decode_total_repair = (
        total_repair + requested
    ).detach()
    ctx.decode_current_interventions = (
        current_interventions + intervention
    ).detach()
    ctx.decode_total_interventions = (
        total_interventions + intervention
    ).detach()

    # Generic state is retained for callers that inspect the current token.
    # Avoid scalar extraction here; aggregate() performs it only on demand.
    del layer_idx
    return args, kwargs


# =============================================================================
# Barrier trigger, bounded closed-form repair, and hooks
# =============================================================================

def _trigger(
    stats: TokenStats,
    deficit: float,
    normalized_deficit: float,
) -> bool:
    del normalized_deficit
    return bool(
        deficit > float(stats.previous_deficit) + float(GC_EPS)
    )


def _make_hook(ctx: GCContext, layer_idx: int):
    def hook(module, args, kwargs):
        del module
        if not ctx.enabled:
            return args, kwargs
        hidden_states, hidden_from_args = _extract_pre_hook_hidden(
            args,
            kwargs,
        )
        if (
            hidden_states is None
            or hidden_states.ndim != 3
            or int(hidden_states.shape[0]) != 1
        ):
            return args, kwargs

        is_prefill = bool(int(hidden_states.shape[1]) > 1)
        if is_prefill:
            geometry = _build_geometry(
                ctx,
                layer_idx,
                hidden_states,
            )
        else:
            if not GC_DECODE_STEER:
                return args, kwargs
            geometry = ctx.geometries.get(int(layer_idx))
        if geometry is None:
            return args, kwargs
        if not is_prefill:
            return _apply_decode_repair(
                ctx=ctx,
                geometry=geometry,
                layer_idx=layer_idx,
                hidden_states=hidden_states,
                hidden_from_args=hidden_from_args,
                args=args,
                kwargs=kwargs,
            )

        target_index = _target_index(ctx, hidden_states)
        hidden = hidden_states[0].float()
        if (
            target_index < 0
            or target_index >= int(hidden.shape[0])
        ):
            return args, kwargs

        state = hidden[target_index]
        (
            support,
            tau,
            deficit,
            normalized_deficit,
            direction,
        ) = _support_direction(geometry, state)
        should_repair = _trigger(
            ctx.stats,
            deficit,
            normalized_deficit,
        )
        intervened = bool(GC_STEER and should_repair)
        repair_norm = 0.0

        if intervened:
            requested = float(GC_ALPHA) * deficit
            requested = min(
                requested,
                float(GC_MAX_DELTA_NORM),
            )
            requested = max(0.0, requested)

            # Because direction is unit-normalized, this is the unique
            # minimum-L2 update for the chosen direction-aligned local
            # half-space.  The layer cap is incorporated into the requested
            # support restoration.
            delta = requested * direction.float()
            repair_norm = float(delta.norm().detach().cpu())
            if repair_norm > float(GC_EPS):
                new_hidden = hidden_states.clone()
                new_hidden[:, target_index, :] = (
                    new_hidden[:, target_index, :]
                    + delta.to(
                        device=hidden_states.device,
                        dtype=hidden_states.dtype,
                    )[None, :]
                )
                args, kwargs = _replace_pre_hook_hidden(
                    args,
                    kwargs,
                    new_hidden,
                    hidden_from_args,
                )
                ctx.stats.cumulative_repair += repair_norm
                ctx.stats.active_layers.append(int(layer_idx))
            else:
                intervened = False

        ctx.trace.write(
            {
                "call_index": int(ctx.call_index),
                "generation_step": int(ctx.generation_step),
                "generated_token_id": (
                    None
                    if ctx.current_token_id is None
                    else int(ctx.current_token_id)
                ),
                "generated_token_text": _decode_token(
                    ctx.tokenizer,
                    ctx.current_token_id,
                ),
                "method_version": METHOD_VERSION,
                "hypothesis_id": HYPOTHESIS_ID,
                "grounding_mode": GC_GROUNDING_MODE,
                "vision_prior_source": ctx.vision_prior_source,
                "anchor_layer": (
                    -1
                    if ctx.shared_anchor_layer is None
                    else int(ctx.shared_anchor_layer)
                ),
                "layer": int(layer_idx),
                "effective_subspace_dimension": int(
                    geometry.dim
                ),
                "support": float(support),
                "barrier": float(tau),
                "MAD": float(geometry.sigma),
                "raw_deficit": float(deficit),
                "normalized_deficit": float(
                    normalized_deficit
                ),
                "previous_deficit": float(
                    ctx.stats.previous_deficit
                ),
                "previous_normalized_deficit": float(
                    ctx.stats.previous_normalized_deficit
                ),
                "running_max_deficit": float(
                    ctx.stats.running_max_deficit
                ),
                "trigger": bool(should_repair),
                "intervened": bool(intervened),
                "repair_norm": float(repair_norm),
                "cumulative_repair": float(
                    ctx.stats.cumulative_repair
                ),
                "active_layers": list(ctx.stats.active_layers),
                "full_prefill_count": int(
                    ctx.full_prefill_count
                ),
                **ctx.grounding_diagnostics,
            }
        )

        ctx.stats.previous_deficit = float(deficit)
        ctx.stats.previous_normalized_deficit = float(
            normalized_deficit
        )
        ctx.stats.running_max_deficit = max(
            float(ctx.stats.running_max_deficit),
            float(deficit),
        )
        return args, kwargs

    return hook


def _resolve_layers(model) -> List[int]:
    decoder_layers = _get_decoder_layers(model)
    layer_count = len(decoder_layers)
    if GC_CANDIDATE_LAYERS is None:
        return list(range(layer_count))
    resolved: List[int] = []
    for value in GC_CANDIDATE_LAYERS:
        layer = int(value)
        if layer < 0:
            layer = layer_count + layer
        if 0 <= layer < layer_count:
            resolved.append(layer)
    return sorted(set(resolved)) or list(range(layer_count))


def _register_hooks(model, ctx: GCContext) -> None:
    layers = _get_decoder_layers(model)
    for layer_idx in _resolve_layers(model):
        handle = layers[layer_idx].register_forward_pre_hook(
            _make_hook(ctx, int(layer_idx)),
            with_kwargs=True,
        )
        ctx.handles.append(handle)


def _remove_hooks(ctx: Optional[GCContext]) -> None:
    if ctx is None:
        return
    for handle in ctx.handles:
        try:
            handle.remove()
        except Exception:
            pass
    ctx.handles = []


def _build_step_state(
    step: int,
    next_token: torch.Tensor,
    tokenizer=None,
    gc_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    selected_id = int(next_token.item())
    state: Dict[str, Any] = {
        "step": int(step),
        "selected_token_id": selected_id,
        "selected_token": _decode_token(
            tokenizer,
            selected_id,
        ),
    }
    if gc_info:
        state.update(gc_info)
    return state


# =============================================================================
# Single-prefill cached greedy generation
# =============================================================================

@torch.inference_mode()
def ours_generate(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    images=None,
    image_sizes=None,
    max_new_tokens: int = 16,
    eos_token_id=None,
    use_cache: bool = True,
    state_hook: Optional[
        Callable[[Dict[str, Any]], None]
    ] = None,
    **kwargs,
) -> torch.Tensor:
    del use_cache, kwargs
    if input_ids is None:
        raise ValueError("input_ids cannot be None.")
    if int(input_ids.shape[0]) != 1:
        raise ValueError(
            "InVEST currently supports batch size 1."
        )

    device = input_ids.device
    eos_ids = _get_eos_ids(
        model,
        tokenizer,
        eos_token_id=eos_token_id,
    )
    generated: List[torch.Tensor] = []
    ctx: Optional[GCContext] = None

    global _GENERATE_CALL_INDEX
    _GENERATE_CALL_INDEX += 1

    try:
        ctx = GCContext(
            model=model,
            input_ids=input_ids,
            images=images,
            tokenizer=tokenizer,
        )
        ctx.call_index = int(_GENERATE_CALL_INDEX)
        ctx.reset_token(generation_step=-1, token_id=None)
        _register_hooks(model, ctx)

        # The only full multimodal prefill.
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            images=images,
            image_sizes=image_sizes,
            use_cache=True,
            output_hidden_states=False,
            return_dict=True,
        )
        ctx.full_prefill_count = 1
        past_key_values = outputs.past_key_values

        # Keep the already registered hooks for cached continuation.  They
        # reuse the prompt geometry and never rebuild it or issue an
        # auxiliary forward.
        if not GC_DECODE_STEER:
            _remove_hooks(ctx)

        if GC_DEBUG_PRINT:
            print(
                "[InVEST] "
                f"call={ctx.call_index} "
                f"grounding={GC_GROUNDING_MODE} "
                f"scope={GC_SCOPE} trigger={GC_TRIGGER} "
                f"q={GC_QUANTILE} alpha={GC_ALPHA} "
                f"cap={GC_MAX_DELTA_NORM} "
                f"decode_layer_cap={GC_DECODE_LAYER_CAP:.6f} "
                f"anchor={ctx.shared_anchor_layer}",
                flush=True,
            )

        for step in range(int(max_new_tokens)):
            logits = outputs.logits[:, -1, :]
            next_token = torch.argmax(logits, dim=-1)
            selected_id = int(next_token.item())
            generated.append(next_token[:, None])

            if state_hook is not None:
                state_hook(
                    _build_step_state(
                        step=step,
                        next_token=next_token,
                        tokenizer=tokenizer,
                        gc_info=ctx.aggregate(),
                    )
                )

            if eos_ids and selected_id in eos_ids:
                break
            if step + 1 >= int(max_new_tokens):
                break

            past_length = _cache_len(past_key_values)
            step_attention_mask = torch.ones(
                (1, past_length + 1),
                dtype=torch.long,
                device=device,
            )
            if GC_DECODE_STEER:
                ctx.reset_token(
                    generation_step=step + 1,
                    token_id=selected_id,
                )
                ctx.decode_forward_count += 1
            outputs = model(
                input_ids=next_token[:, None],
                attention_mask=step_attention_mask,
                past_key_values=past_key_values,
                images=images,
                image_sizes=image_sizes,
                use_cache=True,
                output_hidden_states=False,
                return_dict=True,
            )
            past_key_values = outputs.past_key_values
    finally:
        _remove_hooks(ctx)
        if ctx is not None:
            try:
                ctx.trace.close()
            except Exception:
                pass

    if not generated:
        return input_ids.new_empty((1, 0))
    return torch.cat(generated, dim=1)


def patch_llava_generate(model, tokenizer=None):
    """Patch ``model.generate`` with InVEST greedy generation."""

    def wrapped_generate(self, *args, **kwargs):
        if args:
            input_ids = args[0]
        else:
            input_ids = kwargs.pop("input_ids", None)
            if input_ids is None:
                input_ids = kwargs.pop("inputs", None)
        return ours_generate(
            model=self,
            tokenizer=tokenizer,
            input_ids=input_ids,
            **kwargs,
        )

    model.generate = types.MethodType(wrapped_generate, model)
    print(
        "[InVEST] semantic_tokenwise_ridge=1 "
        "null_calibrated_salience=1 projected_frame=1 "
        "rank_normalized_salience=1 c0_radial_support=1 "
        "quantile_barrier=0.90 trigger=support_increase "
        "partial_repair=0.15 cap=0.12 "
        "multimodal_prefills=1 decode_steering=1 "
        "decode_barrier=inverse_sqrt_floor_sqrt_alpha "
        "decode_trust_region=derived "
        "extra_forwards=0 raw_attention=0",
        flush=True,
    )
    return model


# =============================================================================
# Efficient persistent-decoding specialization
# =============================================================================

def _efficient_support_direction(
    geometry: LayerGeometry,
    x: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Evaluate the prompt-derived support geometry with cached tensor bases."""

    basis = geometry.basis
    if basis.device != x.device or basis.dtype != torch.float32:
        basis = basis.to(device=x.device, dtype=torch.float32)
    x_float = x.float()
    coordinates = x_float @ basis
    support = coordinates.norm()

    frame = geometry.salience_frame
    importance = geometry.salience_importance
    beta = float(geometry.salience_beta)
    if (
        not isinstance(frame, torch.Tensor)
        or not isinstance(importance, torch.Tensor)
        or beta <= float(GC_EPS)
    ):
        projected = basis @ coordinates
        direction = projected / support.clamp_min(float(GC_EPS))
        return support, direction

    if frame.device != x.device or frame.dtype != torch.float32:
        frame = frame.to(device=x.device, dtype=torch.float32)
    if (
        importance.device != x.device
        or importance.dtype != torch.float32
    ):
        importance = importance.to(
            device=x.device,
            dtype=torch.float32,
        )

    scaled_basis = getattr(geometry, "_scaled_basis", None)
    scaled_frame = getattr(geometry, "_scaled_frame", None)
    if (
        not isinstance(scaled_basis, torch.Tensor)
        or scaled_basis.device != x.device
        or not isinstance(scaled_frame, torch.Tensor)
        or scaled_frame.device != x.device
    ):
        scaled_basis = (1.0 - beta) * basis
        scaled_frame = frame * (beta * importance)[None, :]
        geometry._scaled_basis = scaled_basis
        geometry._scaled_frame = scaled_frame

    mixed = (
        scaled_basis @ coordinates
        + scaled_frame @ (frame.transpose(0, 1) @ x_float)
    )
    mixed_norm = mixed.norm()
    direction = mixed / mixed_norm.clamp_min(float(GC_EPS))
    return support, direction


def _efficient_token_scalars(ctx: GCContext) -> Tuple[float, float]:
    """Cache the two scalar schedules once per generated token."""

    step = max(1, int(ctx.generation_step))
    if getattr(ctx, "_scalar_step", None) != step:
        ctx._scalar_step = step
        ctx._retention = max(
            float(GC_DECODE_RETENTION_FLOOR),
            1.0 / math.sqrt(float(step)),
        )
        ctx._sequence_budget = float(GC_MAX_DELTA_NORM) * (
            1.0 + math.log(float(step))
        )
    return float(ctx._retention), float(ctx._sequence_budget)


def _apply_decode_repair(
    ctx: GCContext,
    geometry: LayerGeometry,
    layer_idx: int,
    hidden_states: torch.Tensor,
    hidden_from_args: bool,
    args,
    kwargs,
):
    """Fast tensor-native cached-decoding repair."""

    target_index = _target_index(ctx, hidden_states)
    if target_index < 0 or target_index >= int(hidden_states.shape[1]):
        return args, kwargs

    state = hidden_states[0, target_index, :].float()
    support, direction = _efficient_support_direction(geometry, state)
    retention, sequence_budget = _efficient_token_scalars(ctx)
    ctx.decode_retention = retention
    deficit = (
        float(geometry.tau) * retention - support
    ).clamp_min(0.0)

    zero = torch.zeros_like(support)
    previous = (
        ctx.decode_previous_deficit
        if isinstance(ctx.decode_previous_deficit, torch.Tensor)
        else zero
    )
    current_repair = (
        ctx.decode_current_repair
        if isinstance(ctx.decode_current_repair, torch.Tensor)
        else zero
    )
    total_repair = (
        ctx.decode_total_repair
        if isinstance(ctx.decode_total_repair, torch.Tensor)
        else zero
    )
    trigger = (deficit > previous + float(GC_EPS)).to(
        dtype=deficit.dtype
    )
    requested = (float(GC_ALPHA) * deficit * trigger).clamp(
        min=0.0,
        max=float(GC_DECODE_LAYER_CAP),
    )
    requested = torch.minimum(
        requested,
        (
            float(GC_DECODE_TOKEN_BUDGET) - current_repair
        ).clamp_min(0.0),
    )
    requested = torch.minimum(
        requested,
        (sequence_budget - total_repair).clamp_min(0.0),
    )

    delta = (requested * direction).to(dtype=hidden_states.dtype)
    if int(hidden_states.shape[1]) == 1 and target_index == 0:
        new_hidden = hidden_states + delta.view(1, 1, -1)
    else:
        new_hidden = hidden_states.clone()
        new_hidden[:, target_index, :] = (
            new_hidden[:, target_index, :] + delta[None, :]
        )
    args, kwargs = _replace_pre_hook_hidden(
        args,
        kwargs,
        new_hidden,
        hidden_from_args,
    )
    ctx.decode_previous_deficit = deficit.detach()
    ctx.decode_current_repair = (current_repair + requested).detach()
    ctx.decode_total_repair = (total_repair + requested).detach()
    del layer_idx
    return args, kwargs


_PROMPT_RESET_TOKEN = GCContext.reset_token


def _support_loss_frontiers(
    active_layers: Sequence[int],
) -> List[int]:
    """Return the terminal layer of each contiguous active-layer episode."""

    active = sorted(set(int(layer) for layer in active_layers))
    return [
        layer
        for index, layer in enumerate(active)
        if index + 1 == len(active)
        or active[index + 1] != layer + 1
    ]


def _efficient_reset_token(
    self: GCContext,
    generation_step: int,
    token_id: Optional[int],
) -> None:
    """Prune dense prompt hooks when entering cached decoding."""

    entering_cached_decode = bool(
        int(generation_step) >= 1
        and int(self.generation_step) < 0
        and int(self.full_prefill_count) == 1
        and not getattr(self, "_decode_hooks_pruned", False)
    )
    if entering_cached_decode:
        active = sorted(
            {
                int(layer)
                for layer in self.stats.active_layers
                if int(layer) in self.geometries
            }
        )
        frontiers = _support_loss_frontiers(active)
        self.decode_layers = tuple(frontiers)
        self._decode_hooks_pruned = True

        _remove_hooks(self)
        layers = _get_decoder_layers(self.model)
        for layer_idx in frontiers:
            handle = layers[layer_idx].register_forward_pre_hook(
                _make_hook(self, layer_idx),
                with_kwargs=True,
            )
            self.handles.append(handle)

    _PROMPT_RESET_TOKEN(
        self,
        generation_step=generation_step,
        token_id=token_id,
    )


_decode_support_direction_tensor = _efficient_support_direction
GCContext.reset_token = _efficient_reset_token

__all__ = [
    "METHOD_VERSION",
    "ours_generate",
    "patch_llava_generate",
]
