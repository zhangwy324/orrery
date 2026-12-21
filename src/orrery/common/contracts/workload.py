"""What a job runs: the model (``ModelSpec``) and its split across devices (``ParallelPlan``)."""

import keyword
import re
from enum import StrEnum
from typing import Annotated, Any, ClassVar, Literal, Self

from pydantic import Field, GetCoreSchemaHandler, JsonValue, model_validator
from pydantic_core import CoreSchema, core_schema

from orrery.common.core import Contract, NonBlank


class Precision(StrEnum):
    """A numeric format for compute, as datasheets and training configs name them."""

    FP32 = "fp32"
    TF32 = "tf32"
    BF16 = "bf16"
    FP16 = "fp16"
    FP8 = "fp8"
    FP4 = "fp4"
    INT8 = "int8"
    INT4 = "int4"

    @property
    def is_integer(self) -> bool:
        """Whether this format is an integer one, counted in ops rather than FLOP."""
        return self.value.startswith("int")


_FACTORY = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*", re.ASCII)


class FactoryRef(str):
    """Where a model factory lives, ``"package.module:build"``: parsed here, imported only
    by the boxes that build models (FR-TR-1)."""

    __slots__ = ()

    def __new__(cls, value: str) -> Self:
        if (
            not isinstance(value, str)  # pyright: ignore[reportUnnecessaryIsInstance]
            or not _FACTORY.fullmatch(value)
            or any(keyword.iskeyword(part) for part in re.split(r"[.:]", value))
        ):
            raise ValueError(f"not a factory reference (module:function): {value!r}")
        return super().__new__(cls, value)

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> CoreSchema:
        return core_schema.no_info_after_validator_function(
            cls,
            core_schema.str_schema(strict=True),
            serialization=core_schema.plain_serializer_function_ser_schema(str, when_used="json"),
        )


class KnobRole(StrEnum):
    """What a scaling knob changes when a model is resized (PRD §5.1)."""

    WIDTH = "width"
    DEPTH = "depth"
    HEADS = "heads"
    FFN = "ffn"
    EXPERTS = "experts"
    VOCAB = "vocab"
    CONTEXT = "context"


class ScalingKnob(Contract):
    """One config key a factory model is resized through: ``role`` names what it changes."""

    role: KnobRole
    key: NonBlank


# The Hub's rules for each part: 1 to 96 of [A-Za-z0-9._-], not starting or ending with
# "-" or ".", and no "--" or "..".
_HF_PART_RE = re.compile(r"(?!.*(?:--|\.\.))[A-Za-z0-9_](?:[A-Za-z0-9._-]{0,94}[A-Za-z0-9_])?")


def _check_hub_id(value: str, what: str) -> None:
    """Raise ``ValueError`` unless ``value`` is ``"org/name"`` or ``"name"`` by the Hub's rules."""
    parts = value.split("/") if isinstance(value, str) else []  # pyright: ignore[reportUnnecessaryIsInstance]
    if not 1 <= len(parts) <= 2 or not all(_HF_PART_RE.fullmatch(p) for p in parts):
        raise ValueError(f"not a Hugging Face {what} id: {value!r}")


class HfModelId(str):
    """A Hugging Face Hub model id, ``"org/name"`` or ``"name"``, by the Hub's naming rules."""

    __slots__ = ()

    def __new__(cls, value: str) -> Self:
        _check_hub_id(value, "model")
        return super().__new__(cls, value)

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> CoreSchema:
        return core_schema.no_info_after_validator_function(
            cls,
            core_schema.str_schema(strict=True),
            serialization=core_schema.plain_serializer_function_ser_schema(str, when_used="json"),
        )


class HfDatasetId(str):
    """A Hugging Face Hub dataset id, ``"org/name"`` or ``"name"``, by the Hub's naming rules.

    The rules are a model id's (``HfModelId``). In JSON it is a plain string.
    """

    __slots__ = ()

    def __new__(cls, value: str) -> Self:
        _check_hub_id(value, "dataset")
        return super().__new__(cls, value)

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> CoreSchema:
        return core_schema.no_info_after_validator_function(
            cls,
            core_schema.str_schema(strict=True),
            serialization=core_schema.plain_serializer_function_ser_schema(str, when_used="json"),
        )


def _config_object(config: JsonValue, what: str) -> dict[str, JsonValue]:
    if not isinstance(config, dict):
        raise ValueError(f"{what} must be a JSON object")
    return config


class HuggingFaceModel(Contract):
    """A model as Hugging Face describes it: a hub id, or the contents of its ``config.json``.

    Exactly one of ``model_id`` and ``config`` is given. Common does not read the config;
    the boxes that build or trace the model do. A model given by config holds a mapping, so
    it is not hashable (one given by id is). Pyright types every one as unhashable, since
    it cannot tell the two apart.
    """

    # config is a JSON payload (a Hugging Face config.json), stored as given.
    mutable_fields: ClassVar[frozenset[str]] = frozenset({"config"})
    __hash__: ClassVar[None]  # for pyright: unhashable (T21-D3)

    kind: Literal["huggingface"] = "huggingface"
    model_id: HfModelId | None = None
    config: JsonValue = None

    @model_validator(mode="after")
    def _one_source(self) -> Self:
        if (self.model_id is None) == (self.config is None):
            raise ValueError("give exactly one of model_id and config")
        if self.config is not None:
            _config_object(self.config, "config")
        return self


class FactoryModel(Contract):
    """User PyTorch code: ``build(config) -> nn.Module``, with its config and scaling knobs.

    Each knob names a top-level config key holding a positive integer; a role appears at
    most once.
    """

    # config is a JSON payload passed to the factory as given.
    mutable_fields: ClassVar[frozenset[str]] = frozenset({"config"})
    __hash__: ClassVar[None]  # for pyright: unhashable (T21-D3)

    kind: Literal["factory"] = "factory"
    factory: FactoryRef
    config: JsonValue
    scaling_knobs: tuple[ScalingKnob, ...] = ()

    @model_validator(mode="after")
    def _knobs_name_config_keys(self) -> Self:
        config = _config_object(self.config, "config")
        roles = [knob.role for knob in self.scaling_knobs]
        if len(set(roles)) != len(roles):
            raise ValueError("a scaling-knob role appears more than once")
        for knob in self.scaling_knobs:
            value = config.get(knob.key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(
                    f"scaling knob {knob.role} names {knob.key!r}, "
                    "which must be a positive integer in config"
                )
        return self


ModelSpec = Annotated[HuggingFaceModel | FactoryModel, Field(discriminator="kind")]
"""A model, as a Hugging Face model or a factory model; JSON tells them apart by ``kind``."""


def max_context(model: ModelSpec) -> int | None:
    """The longest sequence the model's contract states it takes, or None if it states none."""
    match model:
        case HuggingFaceModel(config=dict() as config):
            value = config.get("max_position_embeddings")
        case FactoryModel(config=dict() as config, scaling_knobs=knobs):
            keys = [knob.key for knob in knobs if knob.role is KnobRole.CONTEXT]
            value = config.get(keys[0]) if keys else None
        case _:
            value = None
    # Only an integer states a maximum: a float or a bool is not parsed as one (P9).
    return value if isinstance(value, int) and not isinstance(value, bool) else None


class Recompute(StrEnum):
    """Activation recomputation, as Megatron-LM's ``--recompute-granularity`` names it."""

    SELECTIVE = "selective"
    FULL = "full"


class ParallelPlan(Contract):
    """How a training job is split across devices, in Megatron-LM's vocabulary (FR-IF-1).

    The world size is tensor * pipeline * context * data parallel sizes; expert
    parallelism is carved out of data * context. A virtual pipeline size of 1 means no
    interleaving (Megatron's ``None``). ``zero_stage`` is the ZeRO / FSDP sharding stage,
    allowed with any pipeline size (FSDP composes with it; DeepSpeed's pipeline engine
    takes only 0 and 1, which is the runtime's check, not the plan's). ``seq_length`` is
    the tokens in each sequence. With context parallelism it is cut into 2 * CP chunks for
    load balancing, so it must be a multiple of 2 * CP (as Megatron's argument checks
    require); with sequence parallelism, each context-parallel rank's share is split over
    the tensor-parallel ranks, so it must split evenly too. The plan checks only its own
    consistency: whether it fits a model and a cluster is the performance model's call.
    """

    tensor_model_parallel_size: int = Field(default=1, ge=1)
    pipeline_model_parallel_size: int = Field(default=1, ge=1)
    virtual_pipeline_model_parallel_size: int = Field(default=1, ge=1)
    context_parallel_size: int = Field(default=1, ge=1)
    expert_model_parallel_size: int = Field(default=1, ge=1)
    data_parallel_size: int = Field(default=1, ge=1)
    sequence_parallel: bool = False
    zero_stage: int = Field(default=0, ge=0, le=3)
    micro_batch_size: int = Field(ge=1)
    global_batch_size: int = Field(ge=1)
    seq_length: int = Field(ge=1)
    recompute_granularity: Recompute | None = None
    precision: Precision = Precision.BF16

    @property
    def world_size(self) -> int:
        """How many devices the plan uses."""
        return (
            self.tensor_model_parallel_size
            * self.pipeline_model_parallel_size
            * self.context_parallel_size
            * self.data_parallel_size
        )

    @property
    def gradient_accumulation_steps(self) -> int:
        """Micro-batches each data-parallel rank runs per optimizer step."""
        return self.global_batch_size // (self.micro_batch_size * self.data_parallel_size)

    @property
    def tokens_per_step(self) -> int:
        """Tokens in each optimizer step: the global batch of sequences times their length."""
        return self.global_batch_size * self.seq_length

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        per_step = self.micro_batch_size * self.data_parallel_size
        if self.global_batch_size % per_step:
            raise ValueError(
                f"global batch {self.global_batch_size} is not a multiple of "
                f"micro batch * data parallel = {per_step}"
            )
        if self.virtual_pipeline_model_parallel_size > 1 and self.pipeline_model_parallel_size == 1:
            raise ValueError("virtual pipeline stages need pipeline parallelism")
        expert_pool = self.data_parallel_size * self.context_parallel_size
        if expert_pool % self.expert_model_parallel_size:
            raise ValueError(
                f"expert parallel size {self.expert_model_parallel_size} does not divide "
                f"data * context parallel = {expert_pool}"
            )
        if self.sequence_parallel and self.tensor_model_parallel_size == 1:
            raise ValueError("sequence parallelism needs tensor parallelism")
        cp_chunks = 2 * self.context_parallel_size
        if self.context_parallel_size > 1 and self.seq_length % cp_chunks:
            raise ValueError(
                f"sequence length {self.seq_length} is not a multiple of "
                f"2 * context parallel = {cp_chunks}"
            )
        rank_tokens = self.seq_length // self.context_parallel_size
        if self.sequence_parallel and rank_tokens % self.tensor_model_parallel_size:
            raise ValueError(
                f"each context-parallel rank's {rank_tokens} tokens do not split over "
                f"{self.tensor_model_parallel_size} tensor-parallel ranks"
            )
        return self


class ServingLayout(Contract):
    """How one serving replica is split across devices and stored (FR-SV-4).

    Tensor and pipeline parallel sizes are named as vLLM's engine arguments name them. A
    replica runs on tensor * pipeline parallel accelerators. Expert parallelism shards a
    mixture-of-experts model's experts over the tensor-parallel ranks instead of slicing
    each one, so its size must divide the tensor parallel size (wide expert parallelism,
    over data-parallel attention ranks, is not expressed yet). Weights and the KV cache are
    stored at their own precisions; TF32 is a compute format, stored as FP32, so neither
    takes it.
    """

    tensor_parallel_size: int = Field(default=1, ge=1)
    pipeline_parallel_size: int = Field(default=1, ge=1)
    expert_parallel_size: int = Field(default=1, ge=1)
    weight_precision: Precision = Precision.BF16
    kv_cache_precision: Precision = Precision.BF16

    @property
    def accelerators(self) -> int:
        """How many devices one replica uses."""
        return self.tensor_parallel_size * self.pipeline_parallel_size

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.tensor_parallel_size % self.expert_parallel_size:
            raise ValueError(
                f"expert parallel size {self.expert_parallel_size} does not divide "
                f"tensor parallel size {self.tensor_parallel_size}"
            )
        for what, precision in (
            ("weights", self.weight_precision),
            ("the KV cache", self.kv_cache_precision),
        ):
            if precision is Precision.TF32:
                raise ValueError(f"{what} cannot be stored as tf32, a compute format")
        return self


class SequenceState(Contract):
    """One sequence in a serving iteration: tokens it computes now, and tokens it has cached.

    A prefill (or a chunk of one) has many new tokens; a decode step has one. Cached
    tokens are those whose keys and values are already in the KV cache.
    """

    new_tokens: int = Field(ge=1)
    cached_tokens: int = Field(default=0, ge=0)


class BatchState(Contract):
    """The sequences a serving replica runs in one iteration, one entry each (T9-D9)."""

    sequences: tuple[SequenceState, ...] = Field(min_length=1)

    @property
    def new_tokens(self) -> int:
        """Tokens the iteration computes, over every sequence."""
        return sum(s.new_tokens for s in self.sequences)

    @property
    def cached_tokens(self) -> int:
        """Tokens already in the KV cache, over every sequence."""
        return sum(s.cached_tokens for s in self.sequences)
