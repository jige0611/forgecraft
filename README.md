# ForgeCraft

[![Tests](https://github.com/jige0611/forgecraft/actions/workflows/test.yml/badge.svg)](https://github.com/jige0611/forgecraft/actions/workflows/test.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

> RL-based mechanical morphology co-evolution framework  
> 中文文档见 [README.zh-CN.md](README.zh-CN.md)

**ForgeCraft** couples reinforcement learning (PPO + GNN) with evolutionary search (NSGA-II + MAP-Elites) to automatically design, evaluate and optimise mechanical morphologies. The pipeline covers: morphology generation from a part catalog → GNN morphology encoding → PPO policy training → MuJoCo physics evaluation → manufacturing export (STL / STEP / DXF / URDF / BOM).

> **Status (v0.4.0, research prototype)** — the root body now carries a free joint (`<freejoint/>` is emitted by `forgecraft/simulation/builder.py`). Displacement / fall / velocity reward terms therefore receive a signal under the default configuration, and the search has a locomotion gradient. In earlier versions the root was welded to the world frame, so these terms were identically zero; see the "Fixed" entry at the top of [Known limitations](#known-limitations) for the fix and the measurements that verify it.

---

## Quick start

### Installation

```bash
# 1. Core install (Python >= 3.10) — simulation / morphology modelling / geometry & mesh handling
pip install -e .

# 2. Development environment (pytest / ruff)
pip install -e ".[dev]"

# 3. (Optional) GPU simulation (Genesis World, Python < 3.14)
pip install -e ".[gpu]"

# 4. (Optional) Enable other capabilities on demand
pip install -e ".[dashboard]"   # live web dashboard (fastapi + uvicorn)
pip install -e ".[hpo]"         # hyper-parameter optimisation (optuna)
pip install -e ".[dist]"        # Ray distribution
pip install -e ".[mfg]"         # presentation suite: STL tooling + offline rendering (numpy-stl, matplotlib)
pip install -e ".[deploy]"      # ONNX cross-platform deployment
pip install -e ".[analysis]"    # finite element / isogeometric analysis

# 5. Everything at once
pip install -e ".[all]"
```

> GLB / glTF export depends on `scipy` (trimesh face-colour path) and is part of the core dependencies.
> The offline renders under `renders/` require `matplotlib` (`.[mfg]` or `.[all]`).

### Evolve in 30 seconds

```bash
# CPU mode (default)
python -m forgecraft.main --population 20 --generations 10

# GPU mode (requires CUDA)
python -m forgecraft.main --cuda --population 50 --generations 50

# Export manufacturing files: STL / STEP / 3MF / URDF / BOM + manufacturability report
python -m forgecraft.main --generations 100 --export --export-dir design_output

# List available part catalogs / tasks
python -m forgecraft.main --list-catalogs
python -m forgecraft.main --list-tasks
```

### Export from an existing best_body.json

```bash
# Output: STL / URDF / BOM / manufacturability.json / body.json
# --catalog must match the catalog used to generate the body, otherwise mass and
# material estimates are distorted
python -m forgecraft.manufacturing --body-file design_output/best_body.json --catalog speedster

# The output directory defaults to design_output; use --output to override
python -m forgecraft.manufacturing --body-file design_output/best_body.json --catalog speedster --output out
```

For **STEP / DXF drawings / GLB / renders / production package**, use the enhanced export
path in the Python API (`examples/demo_robot/` was generated this way):

```python
from forgecraft.manufacturing import export_all_enhanced

export_all_enhanced(body_data, catalog_specs, "design_output")
```

---

## Example artifacts

`examples/demo_robot/` is a snapshot of a single evolutionary run (generation 89), included to
demonstrate the **geometry modelling and manufacturing export** path:

| File | Description |
|------|-------------|
| `best_body.json` | Best morphology (25 parts / 24 joints; part tree + joint definitions) |
| `evolution_history.json` | Per-generation fitness record |
| `gen89_ind005_report.md` | Manufacturability report (score + diagnostic warnings) |
| `gltf/gen89.glb` | Assembly glTF 2.0 binary (opens in any glTF viewer) |
| `gltf/gen89_exploded.glb` | Exploded-view model |
| `renders/` | 13 offline renders (7 views + 3 paper views, each in normal and exploded variants) |
| `parts_showcase/` | Parameterised part close-ups (**static images**: produced by an auxiliary script outside this repository, not reproducible from the code here) |
| `bom.json` / `manufacturability.json` | Bill of materials (5.244 kg / $157.31) + manufacturability score (overall 0.9925 / manufacturability 0.70) |
| `3d_viewer.html` | Single-file web viewer (open directly in a browser; requires an external glTF scene) |

> ⚠️ This snapshot is the **product of morphology-control co-evolution**: fitness 12954.87,
> including non-zero motion terms such as `speed` 2497.80 and `displacement` 10452.36,
> **8 actuated joints**, and a free joint on the root (`<freejoint/>`), so the displacement /
> velocity rewards do receive a signal.
> Note however its 120 part-part collision pairs, 11 anomalous joint ranges, and
> **three mutually inconsistent mass estimates** (5.244 / 6.233 / 7.005 kg) — the pipeline
> still produces a **prototype-grade morphology**, not an engineering-grade design.
> See [Known limitations](#known-limitations).

![Assembly render](examples/demo_robot/renders/gen89_all_isometric.png)

![Exploded view](examples/demo_robot/renders/gen89_exploded_paper_main_exploded.png)

---

## Core capabilities

```
┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
│ Morph    │ →  │ GNN      │ →  │ PPO      │ →  │ Physics  │ →  │ Mfg.     │
│ generate │    │ encoding │    │ training │    │ sim      │    │ export   │
│ catalog  │    │ encoder  │    │ policy   │    │ MuJoCo   │    │ STL/URDF │
│ generator│    │ batch    │    │ rollout  │    │ Genesis  │    │ STEP/BOM │
└──────────┘    └──────────┘    └──────────┘    └──────────┘    └──────────┘
      ↑                               │                               │
      │        Evolution engine (NSGA-II + MAP-Elites + curriculum)    │
      └───────────────────────────────┴───────────────────────────────┘
```

| Capability | Description |
|------|------|
| **Automatic morphology design** | Assembles arbitrary-topology mechanical bodies from a part catalog |
| **GNN morphology encoding** | Graph neural network encodes a morphology into a fixed-dimension vector |
| **PPO reinforcement learning** | Morphology-conditioned actor/critic training (each individual is trained independently within its own evaluation budget; see Known limitations) |
| **Physics simulation** | MuJoCo (CPU); the `genesis` backend is an optional dependency and this repository ships no performance benchmarks for it |
| **Multi-objective evolution** | NSGA-II Pareto front + MAP-Elites quality-diversity |
| **Manufacturing export** | STL / STEP AP242 (tessellated) / DXF drawings / URDF / ONNX / BOM / GLB / production package |
| **Crash recovery** | Atomic checkpoints + six-level degradation |
| **Automatic HPO** | Optuna TPE + Bayesian GP |

---

## Architecture

```
forgecraft/
├── core/              # morphology modelling + part catalogs + generator
│   ├── morphology.py      MechanicalBody / Part / Joint data structures
│   ├── catalog.py         part catalog (motors / rods / wheels / feet ...)
│   ├── generator.py       random morphology generator
│   ├── loader.py          catalog & task loading
│   └── validation.py      runtime parameter validation
│
├── rl/                # reinforcement learning
│   ├── encoder.py         GNN morphology encoder (message passing + attention)
│   ├── ppo.py             PPO trainer (PPOBuffer + advantage computation)
│   ├── morph_transfer.py  morphology transfer learning (MorphConditionalActor/Critic)
│   ├── pretrain.py        encoder pre-training (SimCLR contrastive)
│   ├── batch_encoder.py   batched GNN encoder
│   ├── batch_ppo.py       batched PPO rollout (inspired by CleanRL)
│   ├── incremental_encoder.py incremental GNN encoding (recompute only mutated parts)
│   └── env.py             MuJoCo RL environment
│
├── evolution/         # evolution engine
│   ├── loop.py            main evolution loop (EvolutionLoop)
│   ├── breeder.py         population breeder (selection + crossover + mutation)
│   ├── evaluator.py       population evaluator (UCB progressive budget)
│   ├── operators.py       genetic operators (crossover/mutation + 10+ mutation types)
│   ├── selection.py       selection operators (elitism / tournament / Pareto)
│   ├── adaptive_mutation.py diversity-driven adaptive mutation
│   ├── map_elites.py      MAP-Elites quality-diversity
│   ├── hyperparam_opt.py  hyper-parameter optimisation (Optuna)
│   ├── recovery.py        crash recovery (atomic checkpoint + 6-level degradation)
│   └── distributed.py     distributed evaluation (Ray + multiprocessing)
│
├── simulation/        # physics simulation
│   ├── builder.py         MuJoCo MJCF scene construction
│   ├── terrain_curriculum.py terrain curriculum learning
│   ├── genesis_backend.py Genesis GPU backend
│   └── backend_registry.py  multi-backend registry
│
├── evaluation/        # evaluation metrics
│   ├── fitness.py         multi-objective fitness (speed / energy / stability / ...)
│   ├── metrics.py         manufacturability metrics
│   └── gpu_engine.py      GPU-accelerated evaluation engine
│
├── geometry/          # parametric geometry (product-grade modelling)
│   ├── parametric.py      9 parametric part generators (motor / bearing / chassis / spring / foot / battery ...)
│   ├── materials.py       PBR material presets (carbon fibre / 7075 aluminium / chrome steel / LiPo / TPU)
│   ├── gltf_scene.py      glTF 2.0 export (normal / exploded)
│   ├── exploded.py        exploded-view hierarchy expansion
│   └── pbr_renderer.py    offline rendering (matplotlib 3D + per-face PBR approximation, 250 DPI)
│
├── analysis/          # finite element / isogeometric analysis (IGA)
│   ├── fea.py             structural FEA (stress / modal)
│   ├── iga_*.py           isogeometric analysis (thermal / fluid / fracture / multiphysics)
│   └── topology.py        topology optimisation
│
├── cam/               # additive manufacturing pre-processing
│   ├── slicer.py          slicing engine
│   ├── infill/            infill patterns (gyroid / honeycomb / lightning ...)
│   └── gcode_writer.py    G-code output
│
├── manufacturing/     # manufacturing export
│   ├── __init__.py            export entry points (export_all / export_all_enhanced)
│   ├── step_exporter.py       STEP AP242 assembly export (tessellated triangles, not analytic B-rep)
│   ├── drawing_generator.py   2D drawings (DXF + tolerance annotations)
│   ├── interference_checker.py part interference / fit checking
│   ├── production_packager.py  one-shot deliverable bundle (ZIP)
│   ├── realtime_feedback.py   real-time manufacturability feedback (embedded in evolution)
│   └── onnx_deploy.py         ONNX deployment validation
│
├── knowledge/         # knowledge store (relational / graph / vector)
├── llm/               # LLM-assisted design (agent + sub-agents)
│
├── experiment/        # experiment management
│   └── management.py      experiment tracking + comparison + experiment manifest
│
├── testing/           # tests
│   ├── test_suite.py      core unit tests
│   └── integration/       integration tests (end-to-end evolution / manufacturing export)
│
├── config.py          # global configuration (SimConfig / RLConfig / EvolutionConfig)
├── main.py            # CLI entry point
└── dashboard*.py      # web visualisation dashboard
```

---

## CLI options

Common options (full list via `python -m forgecraft.main --help`):

```
python -m forgecraft.main [OPTIONS]

  --generations N         generations (default: 10)
  --population N          population size (default: 16)
  --elites N              elites retained (default: 3)
  --cuda                  enable GPU acceleration
  --workers N             parallel worker processes (default: 4)
  --catalog NAME          part catalog (default: primitives)
  --task NAME             task (default: speed)
  --seed SEED             random seed (default: 42)
  --output DIR            result output directory
  --export                export manufacturing files (STL / STEP / 3MF / URDF / BOM)
  --export-dir DIR        export directory (default: design_output)
  --quality LEVEL         geometric precision low|medium|high|ultra (default: high)
  --resume PATH           resume from a checkpoint
  --checkpoint-every N    autosave every N generations (default: 5)
  --curriculum            enable curriculum learning
  --pretrain              pre-train the encoder (SimCLR)
  --map-elites            enable MAP-Elites
  --hpo                   hyper-parameter optimisation
  --distributed           distributed computation (Ray)
  --experiment-name NAME  experiment tracking
  --turbo                 turbo mode (torch.compile)
  --quick                 quick test
  --dashboard             web dashboard
```

> `--catalog` defaults to `primitives`; `examples/demo_robot/` uses the `speedster` catalog,
> which must be passed explicitly when reproducing that snapshot.

---

## Configuration

All parameters are centralised in dataclasses (`forgecraft/config.py`):

```python
from forgecraft.config import EvolutionConfig, RLConfig, SimConfig

evo = EvolutionConfig(
    population_size=50,
    generations=200,
    mutation_rate=0.35,
)

rl = RLConfig(
    hidden_dim=128,
    gnn_layers=3,
    actor_lr=3e-4,
    ppo_epochs=12,
)

sim = SimConfig(
    timestep=0.005,
    max_steps=500,
)
```

---

## Python API

```python
from forgecraft.evolution.loop import EvolutionLoop
from forgecraft.config import EvolutionConfig, TaskConfig
from forgecraft.core.loader import load_catalog, load_task

# 1. Load a catalog and a task
catalog = load_catalog("primitives")
task = load_task("speed").to_task_config()

# 2. Create the evolution loop
loop = EvolutionLoop(
    evo_config=EvolutionConfig(population_size=30),
    task_config=task,
    catalog=catalog.to_part_specs(),
    device="cuda",
    enable_map_elites=True,
)

# 3. Evolve
loop.initialize_population()
loop.run(n_generations=100)

# 4. Export
from forgecraft.manufacturing import export_from_evolution_loop
export_from_evolution_loop(loop, output_dir="design_output")
```

---

## Switching backends

```bash
# MuJoCo CPU (default)
FORGECRAFT_BACKEND=mujoco python -m forgecraft.main

# Genesis GPU backend (optional, requires Python < 3.14)
pip install genesis-world
FORGECRAFT_BACKEND=genesis python -m forgecraft.main --cuda
```

Programmatic switching:

```python
from forgecraft.simulation.backend_registry import BackendRegistry
print(BackendRegistry.get_status())
evaluator = BackendRegistry.create_evaluator("genesis", ...)
```

---

## Tests

Two suites: `forgecraft/testing/` (core unit + integration) and `tests/` (module-level unit tests).

```bash
# Full regression (both suites, 424 items)
pytest

# Core unit tests only
pytest forgecraft/testing/test_suite.py -v

# Integration tests only
pytest forgecraft/testing/integration/ -v

# Skip slow cases
pytest -m "not slow"
```

---

## Docker

```bash
# CPU image
docker compose up forgecraft

# GPU image (requires nvidia-container-toolkit)
docker compose up gpu

# One quick run
docker compose run forgecraft --quick
```

---

## System requirements

| Component | Minimum | Recommended |
|------|------|------|
| Python | 3.10+ | 3.12 |
| GPU | none (CPU) | RTX 3060+ / 8 GB VRAM |
| RAM | 8 GB | 32 GB+ |
| MuJoCo | 3.0+ | latest |
| OS | Windows/Linux/macOS | Linux (CUDA) |

### Validated environment (the combination used for the paper)

Dependencies declare upper bounds rather than pinning exact patch versions. The combination
below is the one the paper's experiments actually ran on; align these versions first if you
observe differences in simulation behaviour:

| Package | Validated version |
|------|------|
| Python | 3.12.13 |
| mujoco | 3.9.0 |
| torch | 2.12.0+cpu |
| numpy | 2.4.6 |
| trimesh | 5.1.0 |
| gymnasium | 1.3.0 |

> Note: a major MuJoCo upgrade changes how `mjModel` sizes its arena. This project no longer
> emits a `<size>` element; the arena is computed from the model (about 13 MB per instance).
> If you change that, re-verify that parallel evaluation no longer raises
> `engine error: Could not allocate memory`.

---

## Optional: standard-parts library

Scripts under `scripts/` such as `extract_nopscad_dimensions.py` can extract standard-part
dimensions (screws / nuts / bearings) from [NopSCADlib](https://github.com/nophead/NopSCADlib)
and generate STL meshes.

That library is distributed under **GPL-3.0**, which is incompatible with this project's MIT
licence, and is therefore **not bundled here**. Fetch it yourself if needed (generating meshes
also requires [OpenSCAD](https://openscad.org/)):

```bash
git clone https://github.com/nophead/NopSCADlib.git
```

---

## Known limitations

This section lists the known defects and scope boundaries of the current version as they stand.
They are **explicitly recorded** limitations, not unknown issues.

> **Fixed: missing free joint on the root body.** In earlier versions
> `forgecraft/simulation/builder.py` emitted only `<body name="..." pos="...">` for the root,
> **without** `<freejoint/>` (that element appeared only in the fallback path
> `_build_fallback_xml()`), so the root was welded to the world frame: after compilation the
> degrees of freedom equalled the number of internal joints, the z component of the `framepos`
> centre-of-mass sensor was constant, the termination condition `_com_z < fall_height` never
> fired, and the `displacement` / `speed` / `velocity` reward terms were identically zero — the
> search received no locomotion signal at all.
>
> This version injects `<freejoint/>` into the root body. Measured: a 6-part body with
> 5 declared joints (2 hinge + 3 fixed) compiles to `nq = 9, nv = 8` (the free joint accounts
> for 7 qpos / 6 dof), with the first joint `type=free qposadr=0 dofadr=0` and the hinges at
> `qposadr = 7, 8`; in a 300-step action-free rollout the centre-of-mass z drops from 0.476 to
> 0.191 (Δ = −0.286 m), the centre-of-mass x moves 0.064 m, and the fall termination triggers at
> step 299. Before the fix all of these quantities were zero.
>
> The same defect masked two errors in `rl/env.py`, fixed here as well: `step()` compared
> NumPy scalars obtained from `sensordata` and returned the result directly as a boolean, so
> `truncated` was `np.bool_` rather than a Python `bool` (violating the Gymnasium contract);
> `reset()` rewrote `qpos` using joint indices, which with a free joint perturbs the base
> position and quaternion together (joint indices no longer match qpos indices). `reset()` now
> addresses elements through `jnt_qposadr` and skips free/ball joints, and `step()` explicitly
> returns Python `bool`.
>
> **End-to-end verification**: after the fix a full run was repeated
> (`--catalog speedster --task speed --population 32 --generations 100 --seed 42`); the
> resulting `examples/demo_robot/` snapshot has fitness = 12954.87 with `speed` = 2497.80 and
> `displacement` = 10452.36 both **non-zero** (before the fix both were always zero and only
> `upright` was non-zero); the automatic seed also found, for the first time, a morphology with
> **8 actuated joints** rather than "0 actuated joints".

### 1. Each individual trains its own policy; there is no shared policy

Every individual evaluation constructs a new `PPOTrainer` (optionally inheriting the previous
trainer state via `prev_trainer_state`) and performs PPO updates within that individual's own
evaluation budget. There is therefore **no** single policy network that generalises across
topologies; the GNN morphology encoding provides a conditioning input, not a shared universal
controller. Cross-topology zero-shot transfer is future work.

### 2. The demo morphology is prototype-grade, not an engineering design

The gen89 individual recorded in `examples/demo_robot/gen89_ind005_report.md`:

| Item | Value |
|------|------|
| Parts / joints | 25 / 24 |
| Actuated joints (`actuated > 0.5`) | 8 |
| Fitness / speed / displacement | 12954.87 / 2497.80 / 10452.36 |
| Total mass | 6.233 kg |
| Manufacturability overall / manufacturability score | 0.9925 / 0.70 |
| Part-part collision pairs | 120 |
| Joint-range warnings | 11 (6 collapsed to `[0, 0]`, 5 spanning more than 4π rad, max 888.18 rad) |
| BOM cost / report cost | $157.31 / $442.11 (two different formulas; see below) |
| 3D-print time / filament | 85.0 h / 2862 g |

> Note: the **same morphology yields three unequal mass figures** — `bom.json` reports
> 5.244 kg, the manufacturability report 6.233 kg, and `torque_budget.total_mass` in
> `manufacturability.json` 7.005 kg; the costs are inconsistent in the same way
> ($157.31 vs $442.11). Each site derives volume and unit price from bounding boxes or part
> parameters with its own formula, and the code never reconciles them. We list all of them
> rather than quoting the most favourable one.

**Why it is still prototype-grade**: the fitness weights bias the search toward "being able to
move", at the cost of parts interpenetrating (120 collision pairs), joint limits pushed to
physically meaningless ranges (e.g. 888 rad), and high total mass and cost. This does not
undermine the usability of the pipeline — it shows precisely that **the fitness function does
not yet include self-collision penalties or physical plausibility constraints on joint limits**,
which is future work. Read this morphology as evidence that "the pipeline is connected end to
end and the search receives a locomotion signal", not as evidence that "evolution produced a
high-performance robot".

### 3. STEP export is tessellated geometry

`manufacturing/step_exporter.py` writes an AP242 file (`FILE_SCHEMA`
`AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF`) whose geometric entities are
`TESSELLATED_ITEM` + `COORDINATES_LIST` + `TRIANGULATED_FACE`, i.e. a **triangle mesh
tessellation**, not an analytic B-rep (no NURBS surfaces, no topological edges). It opens in
viewers that support AP242 tessellation but cannot be used directly for parametric CAD
modelling.

### 4. glTF / rendering dependencies and fidelity

- GLB export requires `scipy` (trimesh face colouring → `scipy.sparse`), already a core dependency;
- The images under `renders/` are produced by matplotlib 3D with a **per-face** PBR
  approximation (Lambert diffuse + Blinn-Phong specular + Fresnel, fixed view direction +Z,
  three weighted lights); this is neither ray tracing nor IBL, so it is illustrative and
  unsuitable for material comparison.

### 5. No performance benchmarks

This repository ships **no** FPS or speed-up benchmark data. The `genesis` backend is an optional
dependency that must be installed and measured separately; throughput figures that appeared in
earlier documentation have been removed.

### 6. Figures in `parts_showcase/` are not reproducible

The three PNGs under `examples/demo_robot/parts_showcase/` were produced by an auxiliary script
**outside** this repository, and no code path here can regenerate them. They are kept as static
illustrations only; the 13 images under `renders/` are fully reproducible via
`export_presentation_suite` / `render_paper_suite`.

### 7. Scope of validation for the distributed evaluation path

Both the Ray and multiprocessing paths in `forgecraft/evolution/distributed.py` reuse the
**same** evaluation implementation as the in-process path (`_evaluate_body_worker_ucb`,
including real rollouts and PPO updates), so results are on the same footing; however, every
result shown in this repository was produced by the in-process parallel evaluator and **no**
Ray-cluster measurements are included. In addition, `RedisTaskQueue` provides only task/result
queue primitives and is not wired into `evaluate_population`; a consumer must be implemented.

### 8. FEA solves on bounding-box meshes, not on part geometry

The meshing in `forgecraft/analysis/fea.py` (`surface_to_tetrahedralize`) takes only the part's
**bounding box** (`extents = bmax - bmin`) and cuts it into a regular grid; the resulting volume
elements fill the entire cuboid, which is **not** a tetrahedralisation of the part surface.
Stress / displacement / safety factor therefore describe "a solid block with the same outline
dimensions as the part" and cannot be used to judge whether a real part would fracture. The IGA
and multiphysics modules under `analysis/` are likewise not wired into the evolution or
manufacturing main paths; they are standalone APIs and were not used for the results here.

### 9. The "compliance" of the topology optimiser is not mechanical compliance

The SIMP loop in `forgecraft/analysis/topology.py` **never assembles or solves** `Ku = f`
(`scipy.sparse.linalg.spsolve` is imported but never called). Its "sensitivity" is
`dc = -p·x^(p-1)`, which depends only on the density field and contains neither the displacement
`u` nor the element stiffness `K0`; in other words it redistributes material under a volume
constraint with **no structural mechanics whatsoever**. The `compliance` field in the returned
result is hard-coded to `0.0` and must not be cited as a compliance value.

### 10. Manufacturability objective: two defects, the fix, and the selection bound

In v0.4.0 this objective had **no effect on selection at all**, and the root cause was not "the
metric is not good enough" but two wiring defects:

1. **The score had no gradient.** All five checks were threshold-triggered with capped
   penalties, giving a theoretical range of only `[0.80, 1.00]`. Sampling 100 random bodies from
   each of 21 catalogs, **7 catalogs** produced identical scores for every body; the torque check
   returned `1.0` outright when a body had no hinge actuators, effectively giving full marks to
   bodies that cannot move.
2. **The weight was never wired up.** `get_weight` read only `reward.components`, whereas the
   task YAMLs put `manufacturability` under `fitness_components` / `fitness_formula`, so the
   lookup always missed and the aggregator silently fell back to a hard-coded `0.05`. The values
   declared in YAML — 0.03 (`multi_objective`) and 0.01 (`speed_density`) — never took effect.

After the fix the five checks are scored continuously (nominal thresholds sit at 0.5, rising
toward 1 with margin and falling toward 0 outside the range), inapplicable checks are dropped
from the weighted sum and the weights renormalised, a separate `fitness_weights` namespace was
added, and the fallback now emits a warning instead of staying silent. The mean within-group
range rose from `0.0240` to `0.2254`, and the number of constant catalogs fell from `7/21` to
`0/21`.

**Criterion (a bound, not a threshold).** Whether the objective can change selection has a
provable upper bound: the ordering of a pair of individuals can only reverse when
`|f_i − f_j| < w·|mfg_i − mfg_j|`. The share of such "at-risk" pairs, `A(w)` (satisfying pairs
over all pairs), is therefore a strict upper bound on the number of inconsistent pairs, and it is
**computable within a single generation** without running counterfactual experiments.
`r = w·Δmfg/σ(fitness)` is merely a monotone proxy for it. Under the same weight, `A(w)` differs
by a factor of 2–6 between two catalogs (`primitives` is 6–8% over `w∈[0.05,1]`,
`parameterized_parts_v7` 12–48%), which is exactly why "the same nominal weight behaves
differently in two catalogs". **The earlier claim that "r ≳ 0.4–0.5 is a critical line" is
withdrawn**: `primitives` shows its first reversal at `r = 0.04`, an order of magnitude below
that supposed line, yet never exceeds 2 of 120 pairs — the ratio can rank, but cannot calibrate.
Recomputation script: `experiments/ablation_manufacturability/recompute_tables.py`.

**Still unresolved.** Raising the weight above the bound (`parameterized_parts_v7`, `w=0.5`,
ratio 0.42–1.32) moves population manufacturability by −0.1753 / +0.0130 / +0.0689 across three
seeds, mean **−0.0311**, with a cross-seed range of 0.244. Given the observed between-group
difference (σ_d = 0.128, two-sided α=0.05, power 80%), detecting an effect of 0.05 would require
52 seeds (about 26 h) and 0.07 would require 27 seeds (about 13.5 h). Under the current
16 × 20 budget the effect is therefore **undetectable**: there is neither evidence that raising
the weight improves evolution nor evidence against it.

**Scalarisation itself is the variable.** Manufacturability enters a scalar fitness as a weighted
component, because the aggregator and the NSGA-II/III front construction consume only scalars. If
it were treated as a third Pareto objective, on the same final-generation populations the
non-dominated set of `primitives` would be 3/16, and the individual with the highest
manufacturability (`mfg = 1.000`) would rank only 8th in fitness — an individual that any
`w=0.05` weighted sum discards but a Pareto rule retains automatically. The negative result here
is therefore about **scalarisation**, not about the information content of the metric; the
three-objective control experiment has not yet been run.

---

## References

This project builds on work in the following areas:

- **Reinforcement learning** — PPO (Schulman et al. 2017), GAE (Schulman et al. 2016)
- **Graph neural networks** — Message Passing GNN (Gilmer et al. 2017)
- **Evolutionary algorithms** — NSGA-II (Deb et al. 2002), MAP-Elites (Mouret & Clune 2015)
- **Morphology evolution** — RoboGrammar (Zhao et al. 2020), EvoCraft
- **Physics simulation** — MuJoCo (Todorov et al. 2012), Genesis World (2025)
- **Manufacturability** — DfAM (Design for Additive Manufacturing)

---

## Licence

MIT License

---

**ForgeCraft** — from zero to manufacture, automatically designing the optimal mechanical morphology.
