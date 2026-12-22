import re
from pathlib import Path

import pytest

from orrery.common import (
    Conflict,
    Contract,
    DatasetSource,
    Derivation,
    FactoryModel,
    FactoryRef,
    FailureSpec,
    HfDatasetId,
    HfModelId,
    HuggingFaceModel,
    Infeasible,
    KnobRole,
    ModelSpec,
    Origin,
    Provenance,
    ProxyRule,
    Recompute,
    ResolvedTrainingJob,
    RunId,
    ScalingKnob,
    TrainingJobRequest,
    TrainingProxyRequest,
    TrainingTargetRequest,
    Unit,
    Value,
    fixtures,
    freeze_json,
    load_config,
)
from orrery.interfaces.plan_text import infeasible_text, plan_text
from orrery.lab import PresetResolver


def _with[C: Contract](contract: C, **changes: object) -> C:
    return type(contract).model_validate({**dict(contract), **changes})


def _preset_job(**target: object) -> ResolvedTrainingJob:
    request = TrainingJobRequest(
        target=TrainingTargetRequest.model_validate({"preset": "large-dense-multi-rack", **target})
    )
    job = PresetResolver().resolve(request, RunId("run-1"))
    assert isinstance(job, ResolvedTrainingJob)
    return job


def _sections(text: str) -> dict[str, str]:
    """Each section's text by its first word, its lines unwrapped."""
    found = (section.partition("\n") for section in text.split("\n\n")[2:])
    return {re.split(r"[:, ]", head)[0]: " ".join(body.split()) for head, _, body in found}


def _estimate_sections(text: str) -> list[str]:
    sections = text.split("\n\n")
    return [" ".join(s.split()) for s in sections if re.match("(Target|Proxy) estimate", s)]


def _value(magnitude: float, unit: Unit, provenance: Provenance = Provenance.ASSUMED) -> Value:
    return Value(magnitude=magnitude, unit=unit, provenance=provenance)


def _with_time_limit(value: Value) -> str:
    """How a plan shows ``value``, given as the time limit."""
    return _shown(plan_text(_preset_job(time_limit=value)), "time_limit")


def _shown(text: str, name: str, section: str = "Target") -> str:
    """The value on the row called ``name``, unwrapped, without its origin."""
    body = next(s for s in text.split("\n\n") if re.match(rf"{section}\b(?! estimate)", s))
    found = re.search(rf"^  {name} +[a-z]+ +(.*(?:\n {{20,}}.*)*)", body, re.MULTILINE)
    assert found, f"no row {name!r}"
    return " ".join(found[1].split())


TRAINING = [r for _, r in fixtures.resolutions() if isinstance(r, ResolvedTrainingJob)]


@pytest.mark.parametrize("job", TRAINING)
def test_plan_shows_every_resolved_value_with_its_origin(job: ResolvedTrainingJob) -> None:
    text = plan_text(job)
    rows: dict[str, str] = {}
    for section in text.split("\n\n"):
        side = section.split(":")[0].lower()
        for name, origin in re.findall(r"^  (\w+) +(user|preset|derived|default) ", section, re.M):
            path = {
                "nodes": "resources.nodes",
                "accelerators_per_node": "resources.accelerators_per_node",
                "time_limit": "resources.time_limit",
                "time_budget": "time_budget",
                "fidelity": "fidelity",
            }.get(name, f"{side}.{name}")
            rows[path] = origin
    assert rows == {path: str(origin) for path, origin in job.origins.items()}


def test_plan_of_the_preset_shows_the_target() -> None:
    text = plan_text(_preset_job())
    assert text.startswith("Training job from preset large-dense-multi-rack\n")
    assert _shown(text, "cluster") == (
        "multi-rack: 16 nodes of DGX-H100, each with 8 x H100-SXM5 "
        "accelerator: memory 80 GiB, bandwidth 3.35 TB/s (assumed) "
        "peak compute: fp32 67 TFLOP/s, tf32 494.5 TFLOP/s, bf16 989.5 TFLOP/s, "
        "fp16 989.5 TFLOP/s, fp8 1,979 TFLOP/s, int8 1,979 TOP/s (assumed) "
        "host memory: 2 TiB (assumed) "
        "in a node: NVLink 4, bandwidth 450 GB/s, latency 1 us (assumed) "
        "rack: 4 nodes each, InfiniBand NDR 400, bandwidth 400 Gbit/s, latency 2 us (assumed), "
        "oversubscription 1.0 "
        "spine: 4 rack groups each, InfiniBand NDR 400, bandwidth 400 Gbit/s, "
        "latency 2 us (assumed), oversubscription 2.0 "
        "storage: parallel filesystem, capacity 10 PB, read 1 TB/s, write 500 GB/s (assumed) "
        "mean time between failures: accelerator 50,000 h, node 20,000 h, link 100,000 h (assumed)"
    )
    assert _shown(text, "model") == (
        'Hugging Face config: architectures ["LlamaForCausalLM"], hidden_size 8192, '
        "intermediate_size 28672, max_position_embeddings 8192, model_type llama, "
        "num_attention_heads 64, num_hidden_layers 80, num_key_value_heads 8, "
        "rms_norm_eps 1e-05, rope_theta 500000.0, tie_word_embeddings false, vocab_size 128256"
    )
    assert _shown(text, "plan") == (
        "128 accelerators = tensor 8 x pipeline 4 x context 1 x data 4 "
        "expert parallel 1, virtual pipeline 1, sequence parallel on, ZeRO stage 0 "
        "global batch 2,048 x 8,192 tokens, micro-batch 1, gradient accumulation 512 "
        "precision bf16, recompute none"
    )
    assert _shown(text, "training_tokens") == "15 trillion tokens (assumed)"
    assert _shown(text, "nodes") == "16"
    assert _shown(text, "accelerators_per_node") == "8"
    assert _shown(text, "time_limit") == "none"


def test_plan_of_the_preset_shows_the_proxy() -> None:
    text = plan_text(_preset_job())
    assert "  fidelity               default  real\n" in text
    assert _shown(text, "model", "Proxy").startswith("Hugging Face config: architectures")
    assert "hidden_size 256," in _shown(text, "model", "Proxy")
    assert _shown(text, "plan", "Proxy").startswith("1 accelerator = tensor 1 x")
    assert "sequence parallel off" in _shown(text, "plan", "Proxy")
    assert _shown(text, "dataset", "Proxy") == (
        "HuggingFaceFW/fineweb-edu, subset sample-10BT, split train, latest revision"
    )
    assert _shown(text, "tokenizer", "Proxy") == "hf-internal-testing/llama-tokenizer"
    assert _shown(text, "hyperparameters", "Proxy") == (
        "learning_rate 0.0003, warmup_steps 100, schedule cosine, weight_decay 0.1"
    )
    assert _shown(text, "steps", "Proxy") == "33,931"
    assert _shown(text, "seed", "Proxy") == "1234"
    assert _shown(text, "time_budget", "Proxy") == "1 h (assumed)"


def test_plan_of_the_preset_shows_both_estimates_rounded_with_provenance_and_range() -> None:
    source = "estimated by fake performance model (orrery.common.FakePerformanceModel)"
    assert _estimate_sections(plan_text(_preset_job())) == [
        "Target estimate, without failures or queueing "
        "run time 1,343 d (modeled, 1,074 to 1,611) "
        "accelerator time 4.124 million GPU-h (modeled, 3.299 million to 4.949 million) "
        "parameters 70.55 billion (modeled) "
        "steps 894,070 "
        "time per step 129.7 s (modeled, 103.8 to 155.7) "
        "compute 112.1 s, communication 16.82 s, bubble 0.7557 s, optimizer 0.01084 s (modeled) "
        "throughput 129,300 tokens/s (modeled, 103,500 to 155,200) "
        "training compute 6.35e+24 FLOP (modeled, 5.08e+24 to 7.62e+24) "
        "MFU 43.22 % (modeled, 34.58 to 51.87) "
        "accelerator memory needs 57.84 GiB, has 76 GiB (modeled), at the fullest of 4 pipeline "
        "stages parameters 4.229 GiB, gradients 4.229 GiB, optimizer 25.37 GiB, "
        f"activations 21.25 GiB, workspace 2.754 GiB (modeled) {source}",
        "Proxy estimate, on this machine "
        "run time 60 min (modeled, 48 to 72) "
        "accelerator time 3,600 GPU-s (modeled, 2,880 to 4,320) "
        "parameters 20.58 million (modeled) "
        "steps 33,931 "
        "time per step 106.1 ms (modeled, 84.88 to 127.3) "
        "compute 105.4 ms, communication 0 ms, bubble 0 ms, optimizer 0.7349 ms (modeled) "
        "throughput 154,400 tokens/s (modeled, 123,500 to 185,300) "
        "training compute 6.864e+16 FLOP (modeled, 5.491e+16 to 8.237e+16) "
        "MFU 49.65 % (modeled, 39.72 to 59.58) "
        "accelerator memory needs 472.5 MiB, has 7.6 GiB (modeled) "
        "parameters 39.25 MiB, gradients 39.25 MiB, optimizer 235.5 MiB, activations 136 MiB, "
        f"workspace 22.5 MiB (modeled) {source}",
    ]


def test_plan_of_the_preset_shows_the_rules_applied_and_each_conflict_with_its_reason() -> None:
    sections = _sections(plan_text(_preset_job()))
    assert sections["Rules"] == (
        "scale_batch: sets proxy.plan the host's batch of 32 sequences of 512 tokens "
        "target: 16.78 million tokens (modeled) proxy: 16,384 tokens (modeled) "
        "fit_host: sets proxy.model the largest model that fits the host: the tiny dense model "
        "target: 70.55 billion parameters (modeled) proxy: 20.58 million parameters (modeled) "
        "time_budget: sets proxy.steps the steps that fit in 1 h of host time "
        "proxy: 60 min (modeled, 48 to 72)"
    )
    assert sections["Conflicts"] == (
        "tokens_per_parameter: relaxed why: keeping it would take longer than the 1 h time budget "
        "the rule gives: 212.6 tokens per parameter (modeled) "
        "used instead: 27.02 tokens per parameter (modeled)"
    )


def test_plan_says_when_no_rule_was_applied_or_relaxed_and_when_there_is_no_proxy() -> None:
    text = plan_text(fixtures.modeled_training_resolution())
    assert "\n\nProxy: none, a modeled job runs nothing on this machine\n\n" in text
    assert "Proxy estimate" not in text
    assert text.endswith(
        "\n\nRules applied, to derive values\n  none\n\nConflicts, where a rule had to give way\n"
        "  none"
    )


def test_plan_names_no_preset_when_the_request_has_none() -> None:
    assert plan_text(fixtures.proxied_training_resolution()).startswith("Training job\n")


def test_plan_shows_what_the_user_set_as_theirs() -> None:
    limit = _value(1400, Unit.D)
    text = plan_text(_preset_job(nodes=16, time_limit=limit))
    assert "\n  nodes                  user     16\n" in text
    assert "\n  accelerators_per_node  derived  8\n" in text
    assert "\n  time_limit             user     1,400 d (assumed)\n" in text


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        (_value(2880, Unit.MIN), "2,880 min (assumed)"),
        (_value(1.23456789, Unit.H), "1.23456789 h (assumed)"),
        (_value(1234567, Unit.S), "1,234,567 s (assumed)"),
        (_value(1500000, Unit.S), "1.5 million s (assumed)"),
        (_value(2.5e9, Unit.S), "2.5 billion s (assumed)"),
        (_value(1e6, Unit.S), "1 million s (assumed)"),
        (_value(1e15, Unit.S), "1,000,000,000,000,000 s (assumed)"),
        (_value(1e16, Unit.S), "1e+16 s (assumed)"),
        (_value(12, Unit.H, Provenance.MEASURED), "12 h (measured)"),
        (
            Value(magnitude=2, unit=Unit.D, provenance=Provenance.EXTRAPOLATED, band=(1.5, 1234)),
            "2 d (extrapolated, 1.5 to 1,234)",
        ),
    ],
)
def test_plan_shows_a_given_number_exactly_in_its_own_unit(value: Value, shown: str) -> None:
    assert _with_time_limit(value) == shown


def _as_rounded(value: Value) -> str:
    """How a plan shows a computed ``value``, given as what a conflict would have used."""
    conflict = Conflict(
        rule=ProxyRule.TIME_BUDGET,
        default=value,
        used=_with(value, magnitude=2 * value.magnitude + 1, band=None),
        reason="a test",
    )
    text = plan_text(_with(_preset_job(), conflicts=(conflict,)))
    return text.split("the rule gives: ")[1].split("\n")[0]


@pytest.mark.parametrize(
    ("magnitude", "unit", "shown"),
    [
        (86400, Unit.S, "1 d"),
        (86399, Unit.S, "24 h"),
        (3600, Unit.S, "1 h"),
        (90, Unit.S, "1.5 min"),
        (0.5, Unit.MIN, "30 s"),
        (0.0015, Unit.S, "1.5 ms"),
        (1500, Unit.NS, "1.5 us"),
        (0.25, Unit.NS, "0.25 ns"),
        (0, Unit.S, "0 s"),
        (2048, Unit.GIB, "2 TiB"),
        (1.5 * 2**30, Unit.B, "1.5 GiB"),
        (2**20, Unit.B, "1 MiB"),
        (1536, Unit.B, "1.5 KiB"),
        (12, Unit.B, "12 B"),
        (7200, Unit.GPU_S, "2 GPU-h"),
        (0.5, Unit.GPU_H, "1,800 GPU-s"),
        (16384, Unit.TOKENS, "16,384 tokens"),
        (999999, Unit.TOKENS, "999,999 tokens"),
        (1e6, Unit.TOKENS, "1 million tokens"),
        (12345678, Unit.TOKENS, "12.35 million tokens"),
        (999.96e6, Unit.TOKENS, "1 billion tokens"),
        (2.5e12, Unit.TOKENS, "2.5 trillion tokens"),
        (1.5e15, Unit.TOKENS, "1.5e+15 tokens"),
        (999999.5, Unit.TOKENS, "1 million tokens"),
        (12345.6, Unit.TOKENS, "12,350 tokens"),
        (999.94, Unit.TOKENS, "999.9 tokens"),
        (1000.4, Unit.TOKENS, "1,000 tokens"),
        (0.123456, Unit.ONE, "0.1235"),
        (40, Unit.PERCENT, "40 %"),
    ],
)
def test_plan_rounds_a_computed_number_and_picks_a_readable_unit(
    magnitude: float, unit: Unit, shown: str
) -> None:
    assert _as_rounded(_value(magnitude, unit, Provenance.MODELED)) == f"{shown} (modeled)"


def test_plan_labels_each_number_when_their_provenance_differs() -> None:
    job = fixtures.modeled_training_resolution()
    accelerator = job.target.cluster.node.accelerator
    measured = _with(accelerator, memory=_value(79.5, Unit.GIB, Provenance.MEASURED))
    node = _with(job.target.cluster.node, accelerator=measured)
    text = plan_text(_with_target(job, cluster=_with(job.target.cluster, node=node)))
    assert "memory 79.5 GiB (measured), bandwidth 3.35 TB/s (assumed)" in _shown(text, "cluster")


def _with_target(job: ResolvedTrainingJob, **target: object) -> ResolvedTrainingJob:
    """``job`` with target values changed, as if the preset had them."""
    fields = [f"target.{name}" for name in ("model", "cluster", "plan", "training_tokens")]
    marks = {**job.origins, **dict.fromkeys(fields, Origin.PRESET)}
    preset = fixtures.preset_training_request().target
    request = _with(job.request, target=_with(preset, nodes=job.request.target.nodes))
    return _with(
        job,
        request=request,
        target=_with(job.target, **target),
        origins=type(job.origins)(marks),
    )


@pytest.mark.parametrize(
    ("model", "shown"),
    [
        (
            HuggingFaceModel(model_id=HfModelId("org/some-model")),
            "org/some-model, from Hugging Face",
        ),
        (HuggingFaceModel(config=freeze_json({})), "Hugging Face config: empty"),
        (
            HuggingFaceModel(config=freeze_json({"rope": {"type": "yarn", "at": [1, None]}})),
            'Hugging Face config: rope {"at": [1, null], "type": "yarn"}',
        ),
        (
            FactoryModel(
                factory=FactoryRef("my.models:build"),
                config=freeze_json({"d_model": 512, "layers": 8}),
                scaling_knobs=(
                    ScalingKnob(role=KnobRole.WIDTH, key="d_model"),
                    ScalingKnob(role=KnobRole.DEPTH, key="layers"),
                ),
            ),
            "my.models:build, with config: d_model 512, layers 8 "
            "resized through: width by d_model, depth by layers",
        ),
        (
            FactoryModel(factory=FactoryRef("my.models:build"), config=freeze_json({"a": True})),
            "my.models:build, with config: a true resized through: nothing",
        ),
    ],
)
def test_plan_shows_each_kind_of_model(model: ModelSpec, shown: str) -> None:
    text = plan_text(_with_target(fixtures.modeled_training_resolution(), model=model))
    assert _shown(text, "model") == shown


def test_plan_shows_recomputation_and_a_dataset_without_a_subset_at_a_revision() -> None:
    job = fixtures.host_budget_training_resolution()
    assert job.proxy is not None
    dataset = DatasetSource(dataset=HfDatasetId("org/data"), split="train", revision="abc123")
    plan = _with(job.proxy.plan, recompute_granularity=Recompute.SELECTIVE)
    text = plan_text(_with(job, proxy=_with(job.proxy, dataset=dataset, plan=plan)))
    assert _shown(text, "dataset", "Proxy") == "org/data, split train, revision abc123"
    assert _shown(text, "plan", "Proxy").endswith("precision bf16, recompute selective")


def test_plan_shows_a_one_node_cluster_without_links_or_failure_rates() -> None:
    job = fixtures.host_budget_training_resolution()
    cluster = _with(job.target.cluster, failures=FailureSpec())
    rules = [rule for rule in job.proxy_plan if rule.rule is not ProxyRule.SAME_AS_TARGET]
    job = _with(job, proxy_plan=tuple(rules))
    shown = _shown(plan_text(_with_target(job, cluster=cluster)), "cluster")
    assert cluster.node.intra_node_link is None and not cluster.tiers
    assert f"{cluster.name}: 1 node of " in shown
    assert "in a node" not in shown and "oversubscription" not in shown
    assert shown.endswith("mean time between failures: none set")


def test_plan_names_every_source_of_an_estimate_or_says_there_is_none() -> None:
    job = fixtures.modeled_training_resolution()
    estimate = job.target_estimate

    def estimated_by(*sources: str | None) -> str:
        parameters, time, capacity = (
            _with(value, derivation=source and Derivation(formula="f", source=source))
            for value, source in zip(
                (estimate.parameters, estimate.run.time, estimate.memory.capacity),
                sources,
                strict=True,
            )
        )
        changed = _with(
            estimate,
            parameters=parameters,
            run=_with(estimate.run, time=time),
            memory=_with(estimate.memory, capacity=capacity),
        )
        return _estimate_sections(plan_text(_with(job, target_estimate=changed)))[0].split(
            "estimated by "
        )[1]

    assert estimated_by("trace", "roofline", "trace") == "roofline trace"
    assert estimated_by(None, None, "trace") == "trace"
    assert estimated_by(None, None, None) == "not stated"


def test_plan_escapes_characters_that_could_drive_a_terminal_and_keeps_other_scripts() -> None:
    model = HuggingFaceModel(config=freeze_json({"name": "a\x1b[2Jb\nc ~ \u6a21\u578b"}))
    text = plan_text(_with_target(fixtures.modeled_training_resolution(), model=model))
    assert _shown(text, "model") == "Hugging Face config: name a\\x1b[2Jb\\nc ~ \u6a21\u578b"


@pytest.mark.parametrize("job", TRAINING)
def test_plan_fits_100_columns_and_breaks_no_line_inside_a_number_and_its_unit(
    job: ResolvedTrainingJob,
) -> None:
    text = plan_text(job)
    assert text.isascii()
    assert max(len(line) for line in text.split("\n")) <= 100
    assert not re.search(r"[\d.]\n +(TFLOP/s|GiB|MiB|TB/s|GB/s|Gbit/s|us|s|ms|h|tokens)\b", text)


def test_plan_wraps_a_config_value_longer_than_a_line() -> None:
    layers = ["full_attention"] * 40
    model = HuggingFaceModel(config=freeze_json({"layer_types": layers}))
    text = plan_text(_with_target(fixtures.modeled_training_resolution(), model=model))
    assert _shown(text, "model").count("full_attention") == 40
    assert max(len(line) for line in text.split("\n")) <= 100


def test_plan_never_splits_a_word_however_long() -> None:
    word = "long-name-" * 12
    model = HuggingFaceModel(config=freeze_json({"name": word}))
    text = plan_text(_with_target(fixtures.modeled_training_resolution(), model=model))
    assert word in text


def test_plan_indents_the_further_lines_of_a_rule_and_a_conflict() -> None:
    job = _preset_job()
    long = " ".join(["because"] * 30)
    fields = tuple(f"proxy.{name}" for name in ("model", "plan", "steps"))
    rule = _with(job.proxy_plan[0], fields=fields, note=long)
    conflict = _with(job.conflicts[0], reason=long)
    text = plan_text(_with(job, proxy_plan=(rule,), conflicts=(conflict,)))
    further = [line for line in text.split("\n") if line.lstrip().startswith("because")]
    assert len(further) == 5  # the reason starts after "why: "
    assert all(re.match(r"    \S", line) for line in further)


def test_infeasible_shows_the_reason_and_the_nearest_request_as_a_file() -> None:
    request = TrainingJobRequest(
        target=TrainingTargetRequest(preset="large-dense-multi-rack", nodes=20)
    )
    answer = PresetResolver().resolve(request, RunId("run-1"))
    assert isinstance(answer, Infeasible)
    assert infeasible_text(answer) == (
        "This request cannot be met: the request asks for 20 nodes, but cluster 'multi-rack' has "
        "16\n\n"
        "The nearest request that can be met, as a request file:\n\n"
        "kind: training\n"
        "target:\n"
        "  preset: large-dense-multi-rack\n"
        "  nodes: 16"
    )


def test_nearest_request_gives_quantities_in_short_unless_that_loses_something() -> None:
    nearest = TrainingJobRequest(
        target=TrainingTargetRequest(
            training_tokens=_value(1.5e13, Unit.TOKENS), time_limit=_value(24, Unit.H)
        ),
        proxy=TrainingProxyRequest(
            training_tokens=_value(2e6, Unit.TOKENS),
            time_budget=Value(magnitude=2, unit=Unit.H, provenance=Provenance.MODELED),
        ),
    )
    answer = Infeasible(request=TrainingJobRequest(seed=99), reason="a test", nearest=nearest)
    assert infeasible_text(answer).split("as a request file:\n\n")[1] == (
        "kind: training\n"
        "target:\n"
        "  training_tokens: 1.5e13 tokens\n"
        "  time_limit: 24 h\n"
        "proxy:\n"
        "  training_tokens: 2e6 tokens\n"
        "  time_budget:\n"
        "    magnitude: 2.0\n"
        "    unit: h\n"
        "    provenance: modeled"
    )


# Strings that YAML 1.1 or 1.2 reads as something else unless they are quoted.
_LOOKALIKES = (
    *("1e5", "12e4567", "+1e5", "-1E5", ".5", ".inf", "0o17", "017", "0x1f", "7", "1.5"),
    *("1:30", "2026-12-21", "true", "null", "~", "yes", "<<", "", "- a", "a: b", "# a", "it's"),
    *("2001-12-14 21:59:43", "-1 # a", "1 : 2", "- 1", "1 ", "0x1f "),
)
_YAML_LOOKALIKES = {text: text for text in _LOOKALIKES}


@pytest.mark.parametrize(
    "nearest",
    [
        fixtures.oversized_proxy_infeasible().nearest,
        TrainingJobRequest(
            target=TrainingTargetRequest(
                model=HuggingFaceModel(
                    config=freeze_json(
                        {"pad": None, "no": {}, "name": "\u6a21\u578b", **_YAML_LOOKALIKES}
                    )
                ),
                time_limit=_value(1e-5, Unit.D),
            ),
            seed=0,
        ),
    ],
)
def test_nearest_request_loads_back_as_it_is(nearest: TrainingJobRequest, tmp_path: Path) -> None:
    answer = Infeasible(request=TrainingJobRequest(seed=99), reason="a test", nearest=nearest)
    file = infeasible_text(answer).split("as a request file:\n\n")[1]
    assert file.isascii()
    path = tmp_path / "nearest.yaml"
    path.write_text(file, encoding="utf-8")
    assert load_config(path, TrainingJobRequest) == nearest
