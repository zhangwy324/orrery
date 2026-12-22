# Architecture

Orrery is being built to simulate a frontier AI lab on one machine. The idea: you ask for a training run on thousands of accelerators; Orrery predicts how long it would take and what it would cost, runs a small version of it for real on your own hardware, and plays both out in a simulated cluster with a Slurm-style queue, node failures and restarts.

This page explains how the code is divided and how the parts talk to each other. It describes the code as it is now, and says where a part is still only an interface.

## What exists today

Orrery is at an early stage. The shared package, `orrery.common`, is implemented and tested: the core types, the interfaces between the parts, a working fake of each part that others call, and the checks a real implementation must pass. Of the six packages built on it, `catalog`, `perf` and `execution` export stand-ins, so the packages above them can already be written against their public APIs. `lab` has a first resolver, which completes requests that name a preset, and can [run one such job](#running-one-job) to its end in a simulated lab. `results` has an experiment tracker that writes to files, and `render`, which summarizes a finished lab as text and JSON. `interfaces` has the [`orrery` command](#the-command-line): `plan` completes a request, `sbatch --wait` runs a [batch script](#batch-scripts)'s job, and `report` says what happened.

So you can already run a job through a simulated lab, but every part behind it that produces numbers is a fake that returns plausible, made-up numbers. [Try it](#try-it) shows how.

## The central idea: target and proxy

A real lab has one thing, the run, and observes everything about it. Orrery can't run the real thing, so it splits a job in two:

- The **target** is the job you care about: a large model on a large cluster. Its *speed, memory and cost* are computed by a performance model.
- The **proxy** is a small stand-in that runs for real on your machine. Its *quality* (loss curves, eval scores) is measured.

The lab simulation recombines them: the target decides how much simulated time passes, and the proxy supplies what was learned along the way. Because the results mix computed and measured numbers, every reported number says which kind it is.

A job's **fidelity** says how much of it is real: `real` (the proxy runs), `sampled` (part of it runs, the rest is modeled) or `modeled` (there is no proxy).

## Principles

- **Every estimate, measurement and metric is a `Value`**, not a bare float. It carries a unit, a provenance label (measured, modeled, extrapolated or assumed), an optional uncertainty band, and an optional derivation: the formula and the inputs it came from.
- **Requests are completed in one place.** A user may give any part of a request. The resolver fills in the rest and marks where each value came from; every other part works only on complete jobs.
- **Parse once, at the boundary.** Input is parsed strictly into types that cannot hold invalid values, and nothing is coerced: `"8"` is not 8, and `yes` is not 1. Code past the boundary takes those types and does not check them again.
- **Same inputs, same results.** Randomness comes only from named, seeded streams (`Rng`), and IDs from counters. Simulated time is a separate clock from the host's. Numbers measured on the host still vary with the host.
- **Pure where possible.** The performance model is a function of its inputs: no clock, no side effects.
- **The scheduler doesn't know what jobs compute.** Allocation and failures work the same for every kind of job.

## The boxes

The code is divided into **boxes**, one package each under `src/orrery/`. The six that sit on `common` have numbers, which docstrings use ("box 4").

| | Package | Its job | Comparable to | State |
|---|---|---|---|---|
| | `common` | The types every box shares, with fakes, fixtures and conformance checks | | Implemented |
| 1 | `catalog` | What exists: accelerators, clusters, model presets, and a profile of the host | Datasheets, burn-in tests, published recipes | Stand-in: `Catalog` |
| 2 | `perf` | How long work takes and how much memory it needs, at target scale | The physics of the fleet; a performance engineer's estimates | Stand-in: `FakePerformanceModel` |
| 3 | `execution` | Trains, evaluates and serves proxy models for real on the host | PyTorch training stacks, vLLM, eval harnesses | Stand-in: `FakeRunner` |
| 4 | `lab` | Completes requests, and runs the simulated lab over virtual time | Slurm, cluster operations, release management | First resolver: `PresetResolver`; `run_job` runs one job on the fake lab |
| 5 | `results` | Metrics, experiment tracking, the model registry, analysis and reports | Prometheus, Weights & Biases, MLflow | Experiment tracking and a basic report |
| 6 | `interfaces` | The command line and Python SDK | `sbatch`, `squeue`, `vllm serve` | `orrery plan`, `orrery sbatch --wait` and `orrery report`; no SDK yet |

### Which box may import which

```mermaid
flowchart TB
  common
  catalog --> common
  perf --> common
  execution --> common
  results --> common
  lab --> catalog
  lab --> perf
  lab --> execution
  lab --> results
  interfaces --> lab
  interfaces --> results
```

Arrows point from a box to what it may import. `lab` and `interfaces` may also import `common` directly.

- A box's root package (`orrery.perf`) is its public API. The modules under it are private: another box may not import `orrery.perf.anything`.
- `common` may not import torch, so any box can use the shared types without it.
- The top-level `orrery` package imports no box.
- A box may take a fake from `common` only if the fake stands in for that box. Any other box imports the stand-in from the box that provides it, by name: `from orrery.execution import FakeRunner`. Reading a fake as an attribute (`common.FakeRunner`) and `from orrery.common import *` are refused too. The rule is for the package; tests and scripts may use the fakes directly.

[`tests/test_import_layers.py`](../tests/test_import_layers.py) holds this map, and the list of fakes with the box each stands in for, and fails on an import that breaks them. To add a box or a dependency between boxes, change the map there; a new fake in `common` fails the test until it is listed. The test reads the source, so it does not see dynamic imports.

`execution` and `perf` never see each other: the two halves of a job meet in `lab`. A box also doesn't need to import `results` to report to it. `lab` calls a `Tracker` it was given, and metrics are meant to go to a `MetricSink` the same way (the fake lab emits none yet).

## Inside `common`

`common` has two private subpackages, both exported from `orrery.common`:

- **`core`** is the vocabulary: `Value`, units, `VirtualTime`, job and run IDs, `Rng`, strict YAML loading (`load_config`), the directory layout (`LabDir`), and `Contract`.
- **`contracts`** is every type that crosses a box boundary.

`Contract` is the base class of all of those records. It is a frozen pydantic model that parses strictly, hashes, and survives a round trip through JSON unchanged. Its fields must be immutable, so JSON payloads such as a model's config are held as `FrozenJson`. A request's times and token counts may also be given as text, such as `24 h`, which means a `Value` marked assumed; it is held and written as the `Value`.

Data crosses a boundary as a `Contract`. Behaviour crosses it as a `Protocol`, and each protocol comes with a fake and a conformance check.

### Protocols, fakes and checks

| Protocol | Provided by | What it does | Fake | Check |
|---|---|---|---|---|
| `PerformanceModel` | `perf` | Prices a training step or run, memory, checkpoints and serving | `FakePerformanceModel` | `check_performance_model` |
| `Runner` | `execution` | Launches real jobs and returns a handle to drive each | `FakeRunner` | `check_runner` |
| `Resolver` | `lab` | Completes a request, or says why it can't | `FakeResolver` | `check_resolver` |
| `LabAPI` | `lab` | The running lab: submit, queue, nodes, clock, accounting, promotion | `FakeLab` | `check_lab_api` |
| `MetricSink` | `results` | Stores declared metrics on the virtual clock | `InMemoryMetricSink` | `check_metric_sink` |
| `Tracker` | `results` | Experiment tracking in the style of Weights & Biases | `InMemoryTracker` | `check_tracker` |
| `ModelRegistry` | `results` | Model versions, lineage, stages and promotion history | `InMemoryRegistry` | `check_registry` |

The fakes let each box be built and tested before the boxes it depends on exist. The checks keep the fakes honest: a fake and the real implementation must pass the same one. Beside the fakes, `results`' `FileTracker` and `lab`'s `PresetResolver` pass theirs so far; the other checks have only the fakes to pass them. Smaller protocols, such as the handles a `Runner` returns, are covered by the check of the protocol that returns them.

There is no protocol for `catalog` yet. Its stand-in is a `Catalog` class of its own, built from `orrery.common.fixtures`, which has examples of the types a catalogue produces, along with canonical instances of most other contracts. `Catalog().preset(name)` gives a `Preset`, and `calibration(accelerator)` the efficiency curves of the accelerator with that name; it holds one of each, `large-dense-multi-rack` and `H100-SXM5`. Any other name raises a `ValueError` that lists the known ones.

`lab`'s `PresetResolver` completes a training request that names a preset. The target's values come from `Catalog` and its price from the performance model, on the first nodes of the preset's cluster; only its parameter count, which `PerformanceModel` has no call for, and the whole proxy side come from `FakeResolver`. Beside the preset, a request may set `nodes`, `accelerators_per_node` and `time_limit` on its target, and ask for a `modeled` job; anything else is a `ValueError` that names it. Nodes and accelerators per node must hold the preset's plan exactly: what is left out is derived, on as few nodes as possible, and what cannot fit gives an `Infeasible`. A time limit shorter than the run is allowed, as it is in Slurm. A request that names no preset goes to `FakeResolver` as it is.

The fakes take shortcuts. `FakeResolver` answers only the request fixtures, `FakeRunner` follows a seeded loss curve instead of training, and `FakeLab` runs jobs first in, first out on whole nodes.

### The main contracts

| What | Types | Module |
|---|---|---|
| What to run | `ModelSpec`, `ParallelPlan`, `ServingLayout` | `workload.py` |
| What to run it on | `ClusterSpec`, `Placement`; `HostProfile`, `Calibration` | `hardware.py`, `host.py` |
| A complete published setup | `Preset` | `preset.py` |
| What it costs | `StepCost`, `RunEstimate`, `MemoryReport`, `CheckpointCost`, `ServingIterationCost`, `ServingMemory` | `cost.py` |
| A request, and its completed form | `JobRequest`; `ResolvedJob` or `Infeasible` | `request.py` |
| Real work on the host | `RealJob` (training, eval or serving), its handles, `StepReport`, `CheckpointRef`, `EvalResult` | `execution.py` |
| The lab's surface | `LabAPI`, `ConfirmedJob`, `QueuedJob`, `NodeStatus`, `Promotion` | `lab.py` |
| What happened | `LabEvent`, `EventLog`, `JobAccounting` | `events.py` |
| Metrics and tracking | `MetricSpec`, `MetricSample`, `LoggedValue` | `metrics.py`, `tracking.py` |
| Reproducing a run | `RunRecord`: seed, config, software versions, host | `runrecord.py` |
| Released models | `ModelVersion`, `Lineage`, `GateResult` | `registry.py` |
| Files a scenario leaves | `ResultDir` | `resultdir.py` |

The modules are under [`src/orrery/common/contracts/`](../src/orrery/common/contracts/); their docstrings define each type in full. Names follow the tools lab engineers already use: Megatron-LM for parallelism, vLLM for serving, Slurm for job states and Prometheus for metrics.

## How a request flows

A training request goes through these steps. The fakes can do all of them today except the last, which `results` does; the boxes named are where the real implementations belong.

1. **Ask.** A `JobRequest` sets whatever the user cares about, such as a preset name, or a model and a time budget.
2. **Resolve.** The resolver in `lab` completes it into a `ResolvedJob`: a target, a proxy that fits the host, and an estimate for each from `perf`. (A `modeled` job has no proxy, so it skips the parts of the later steps that need one.) Every value is marked as set by the user, taken from a preset, derived by a rule, or a default. If the user's values, or another rule, force a rule to bend, that is listed as a conflict. If the request can't be met, the answer is an `Infeasible` with the reason and the nearest request that can.
3. **Confirm.** `submit` takes only a `ConfirmedJob`, and a job that uses defaults or has conflicts can be confirmed only by explicitly accepting them. Preset and derived values need no acceptance; the resolved job shows them.
4. **Schedule.** `lab` queues the job and allocates nodes when they are free.
5. **Run.** `lab` launches the proxy through a `Runner` and advances it with `handle.step(n)`, which blocks until those steps are done. The lab decides when to step, checkpoint and kill, so what happens in the simulation doesn't depend on how fast the host is.
6. **Record.** Each step reports measured values. `lab`, which owns the virtual clock, stamps them with the simulated time and logs them to a `Tracker`. `execution` has no clock and no tracker.
7. **Fail and restart.** When a node fails, the lab kills the proxy, charges the work lost since the last checkpoint, and relaunches from that checkpoint, or from the start if there is none. A proxy can also fail by itself, by running out of memory for example, which raises `RealJobFailed`; the lab then restarts the job or ends it as `FAILED`.
8. **Report.** Events and accounting go into a result directory, which `render` in `results` turns into a report. There is no contract or fake for reports yet.

A finished run's checkpoint can then be registered as a `ModelVersion` and promoted between stages (candidate, staging, production, archived). A promotion runs the stage's gates, which compare eval scores with thresholds; a failed gate blocks it unless the user overrides, and the override is recorded.

Eval and serving requests are resolved, confirmed and queued the same way, but they run a saved checkpoint on the host and have no target, so no estimates and no conflicts:

- An **eval** is stepped like a training job. It saves no checkpoints, so after a failure it starts again from the beginning, and it ends with an `EvalResult`.
- A **serving** job has no steps and no end. The `ServingHandle` its `Runner` returns answers requests through `submit_request` until it is stopped; `LabAPI` has no call for sending it one yet.

## Running one job

`lab`'s `run_job(job, directory)` creates a lab in `directory`, submits one training job, runs the virtual clock until the job ends, writes the result directory, ready for [`render`](#on-disk), and returns the job's `JobAccounting`: its ID, how it ended and what it used. The lab is `FakeLab` for now, wired to `PresetResolver`, `execution`'s runner and `results`' `FileTracker`, on the cluster of the job's target.

A user has to see and accept a job before anything is written, but a lab runs only jobs it resolved itself. So the caller resolves the request without a lab, under the run ID a new lab gives its first job, and confirms it:

```python
resolved = PresetResolver().resolve(request, FIRST_RUN_ID)
# show it, and stop here if it is Infeasible or the user says no
job = ConfirmedJob(resolved=resolved, accept_defaults=True, accept_conflicts=True)
accounting = run_job(job, Path("lab-1"))
```

`run_job` resolves the request again. The resolver gives the same answer for the same request and run ID; if the answer still differs from what was accepted, the job is refused. So is a directory that isn't empty, since a second lab would start at `run-1` again and write over the first one's files. Every refusal is a `ValueError` that comes before anything is written. A missing directory is created. `check_lab_directory(directory)` makes the checks on the directory alone and creates nothing, so that a user can be told before they are asked to accept the job.

A run that is interrupted leaves its folder with the run's record, checkpoints and tracking so far, but without complete events and accounting, which are written at the end.

## The command line

`orrery` is installed with the package and runs `main` in `orrery.interfaces`. `cli.py` holds it: an argparse parser with a subparser for each command, each naming the function that runs it and returns its exit code.

`orrery plan <request.yaml>` reads a `TrainingJobRequest`, completes it with `lab`'s `PresetResolver`, and prints the result. It runs nothing. The output has every resolved value with its origin, the provenance of every `Value`, the estimates for target and proxy, the rules applied and the conflicts. A request that cannot be met gives the reason and the nearest one that can, as a request file. The exit code is 0 for a plan, 1 for a request that cannot be met, and 2 for an error, which goes to standard error: wrong usage, a file that cannot be read, or a request the resolver cannot complete yet.

`orrery sbatch --wait <job.sh>` reads a [batch script](#batch-scripts), completes its request the same way, and runs the job with [`run_job`](#running-one-job). The whole lab lives and ends in that one process, so without `--wait` the command is refused. In order, it:

1. says why, if the request cannot be met, as `plan` does;
2. checks that the lab's folder can be used: the one `--lab-dir` names, which must be empty or missing, or else a new one in the current directory, the first free of `lab-1`, `lab-2` and so on;
3. prints the same preview as `plan`;
4. asks the user to accept the defaults, if the job uses any, and the conflicts, if a rule was relaxed. `--accept-defaults` and `--accept-conflicts` each answer one question in advance, and are harmless if the job doesn't need them. If a question is left and standard input or output is not a terminal, it stops and names the missing flags. Anything but `y` or `yes`, the end of the input and Ctrl-C included, means no, and leaves no folder;
5. creates the folder, prints its name, runs the job, and prints its ID and how it ended.

`orrery report <folder>` reads only the files in that folder, with [`render`](#on-disk). It prints the summary and writes `report.json` beside them.

| Exit code | `plan` | `sbatch --wait` | `report` |
|---|---|---|---|
| 0 | The request can be met | The job completed | The report was made, however the jobs ended |
| 1 | It cannot be met | It cannot be met, or the job ended any other way, such as `TIMEOUT` | |
| 2 | An error | An error | An error |
| 3 | | The user did not accept the job | |
| 130 | Ctrl-C | Ctrl-C while the job ran | Ctrl-C |

Everything the user asked for goes to standard output, `sbatch`'s preview and questions included. Errors go to standard error, one of them being output that cannot be written.

The text comes from `plan_text` and `infeasible_text` in `plan_text.py`, apart from the commands. Orrery's own words are ASCII; a character the output's encoding lacks is written as an escape.

## Batch scripts

`interfaces` has a private reader (`batch_script.py`) that turns a Slurm-style script into a `TrainingJobRequest`:

```sh
#!/bin/bash
#SBATCH --nodes=16
#SBATCH --gpus-per-node=8
#SBATCH --time=2-00:00:00
orrery job request.yaml
```

The script is parsed, not run by a shell. It holds one command, `orrery job <request.yaml>`, whose relative path starts from the current directory, as it would under `sbatch`. The three directives (also `-N` and `-t`) set the target's `nodes`, `accelerators_per_node` and `time_limit`; they are read as `sbatch` reads them, up to the command, with every `--time` format. Anything else, such as another directive or a shell variable, is refused with the script's name and line. So is a directive that gives a different value from the request file.

## On disk

```
<lab>/
  runs/<run_id>/
    record.json              the run's RunRecord
    checkpoints/step-<n>/
    artifacts/
```

A result directory has the same layout plus `events.jsonl` (one event per line) and `accounting.json`. Its `tracking/` folder is where the `results` box's tracker belongs. It also reserves `scenario.yaml` for the config of an unattended run (a scenario), and `metrics/` for the `results` box; nothing writes those yet. `LabDir`, `ResultDir` and `CheckpointRef` compute these paths.

`FileTracker(result.tracking)` writes each tracked run to `tracking/<run_id>.jsonl`, one line per call as it is made, starting with the project and the run's `RunRecord`. `read_tracked_runs(result.tracking)` gives the runs back, in another process too, and refuses a malformed file with a `ConfigError` naming the file, the line and the field. Both are exported by `orrery.results`.

`render(result, out)`, from the same package, reads a result directory and nothing else, so it can run after the lab's process is gone. It writes `out/report.json` and returns a text summary: how many jobs are in each state, and each job's simulated times, GPU-hours, failures and tracked metrics, every `Value` with its provenance. Under a job's GPU-hours and metrics it names the source their derivations give. That is how to tell a stand-in's numbers from real ones: `FakeRunner`'s loss is labelled measured, as any runner's is, but its source says that it trains nothing. For each metric the report has the number of values logged, the first and the last; the full history stays in `tracking/`. A directory that is missing, incomplete or malformed raises a `ConfigError` and writes nothing; so does one whose accounting differs from its events, or that tracks a run no job ran. A missing `tracking/`, or a job missing from it, is refused only if the job's events hold a proxy's checkpoint, data record or eval result; otherwise the report says the job has no tracked run.

## Try it

In a clone of the repository, with [uv](https://docs.astral.sh/uv/) installed, save this as `request.yaml`:

```yaml
target:
  preset: large-dense-multi-rack
```

and this as `job.sh`:

```sh
#!/bin/bash
orrery job request.yaml
```

Then run a training job of 1,342 simulated days, which takes a few seconds, and see what happened:

```sh
uv run orrery sbatch --wait --accept-defaults --accept-conflicts --lab-dir my-lab job.sh
uv run orrery report my-lab
```

`my-lab/events.jsonl` has everything that happened to the job, in order. Leave the two `--accept` flags out to be asked instead.

## Adding to a box

- Put the implementation in private modules, and export its public API from the box's `__init__.py`.
- If the box provides a protocol, run the matching `check_*` function on it in `tests/<box>/`. Most take a function that makes a fresh instance; `check_runner` and `check_lab_api` also need a way to make a live job fail. The tests of the fakes in `tests/common/` show how.
- Check each contract it produces with `check_round_trip`.
- To change a contract, change the type, its fake, its fixtures and its conformance check in the same pull request, along with this page if it describes them.
