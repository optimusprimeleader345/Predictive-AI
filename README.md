<h1 align="center">
    <p>⚡ <b>EB-JEPA</b></p>
</h1>

<h2 align="center">
    <p><i>Energy-Based Joint-Embedding Predictive Architectures</i></p>
</h2>

<div align="center" style="line-height: 1;">
  <a href="https://github.com/facebookresearch/eb_jepa" target="_blank" style="margin: 2px;"><img alt="Github" src="https://img.shields.io/badge/Github-facebookresearch/eb__jepa-black?logo=github" style="display: inline-block; vertical-align: middle;"/></a>
  <a href="https://arxiv.org/abs/2602.03604" target="_blank" style="margin: 2px;"><img alt="ArXiv" src="https://img.shields.io/badge/arXiv-2602.03604-b5212f?logo=arxiv" style="display: inline-block; vertical-align: middle;"/></a>
</div>

<br>

<p align="center">
  <b><a href="https://ai.facebook.com/research/">Meta AI Research, FAIR</a></b>
</p>

<p align="center">
  <a href="https://x.com/BasileTerv987">Basile Terver</a>,
  Randall Balestriero,
  Megi Dervishi,
  David Fan,
  Quentin Garrido,
  Tushar Nagarajan,
  <br>
  Koustuv Sinha,
  Wancong Zhang,
  Mike Rabbat,
  Yann LeCun,
  Amir Bar
</p>

<p align="center">
  An open source library and tutorial for learning representations for<br>
  prediction and planning using joint embedding predictive architectures.
</p>

<p align="center">
  <img src="docs/archi-schema-eb-jepa.png" alt="EB-JEPA Architecture" width="800">
</p>

> Each example is (almost) self-contained and training takes up to a few hours on a single GPU card.

---

## 🏗️ Architecture & Diagrams

`eb_jepa` is organized around a modular **Energy-Based Joint-Embedding Predictive Architecture** core: observations are mapped into a latent space by an **Encoder**, propagated forward in latent space by a **Predictor** (optionally conditioned on encoded **Actions**), prevented from collapsing by an **Anti-Collapse Regularizer**, and evaluated via frozen **Probes** or **MPC Planners**.

### 1. Core Library Architecture

```mermaid
flowchart TB
    subgraph Core["eb_jepa Core Library"]
        J["JEPA / JEPAbase (jepa.py)"]
        JP["JEPAProbe (jepa.py)"]
        ARC["Architectures (architectures.py)<br/>ResNet5, ResUNet, ImpalaEncoder,<br/>StateOnlyPredictor, RNNPredictor, Projector"]
        LOS["Losses & Regularizers (losses.py)<br/>SquareLossSeq, VCLoss, VICRegLoss,<br/>BCS (SIGReg), VC_IDM_Sim_Regularizer"]
        PLN["Planning (planning.py)<br/>GCAgent, MPPIPlanner, CEMPlanner,<br/>ReprTargetDistMPCObjective"]
        DEC["Decoders (image_decoder.py, state_decoder.py)<br/>ImageDecoder, MLPXYHead, DetHead"]
        DAT["Datasets (datasets/)<br/>MovingMNISTDet, TwoRooms (DotWall)"]
    end

    subgraph Examples["Training & Evaluation Examples"]
        EX1["examples/image_jepa<br/>CIFAR-10 + Linear Probe"]
        EX2["examples/video_jepa<br/>Moving MNIST + DetHead / ImageDecoder"]
        EX3["examples/ac_video_jepa<br/>Two Rooms + MPPI/CEM Planning"]
    end

    DAT --> Examples
    ARC --> J
    LOS --> J
    J --> JP
    DEC --> JP
    J --> PLN
    J --> EX2
    J --> EX3
    PLN --> EX3
    LOS --> EX1
```

### 2. JEPA Training & Unrolling Pipeline

`JEPA.unroll` (`eb_jepa/jepa.py`) supports two prediction modes depending on the task and predictor:
- **`parallel` mode** (used by `video_jepa` with `StateOnlyPredictor` + `ResUNet`): encodes all timesteps, predicts across the sequence in parallel, and re-feeds `context_length` ground-truth states on the left at each unroll step.
- **`autoregressive` mode** (used by `ac_video_jepa` with `RNNPredictor` / `ImpalaEncoder` and during MPC planning): starts from `ctxt_window_time` context states and iteratively appends single-step latent predictions.

```mermaid
flowchart LR
    OBS["Observations x<br/>[B, C, T, H, W]"] --> ENC["Encoder<br/>(ResNet5 / ImpalaEncoder)"]
    ENC --> Z["Latent States z<br/>[B, D, T, H', W']"]

    ACT["Actions a (optional)<br/>[B, A, T]"] --> AENC["Action Encoder<br/>(Identity / Conv)"]

    Z --> REG["Regularizer<br/>(VCLoss / VC_IDM_Sim_Regularizer)"]
    ACT --> REG
    REG --> RLOSS["Anti-Collapse Loss<br/>(Var + Cov + TimeSim + IDM)"]

    Z --> PRED["Predictor<br/>(ResUNet / RNNPredictor)<br/>parallel or autoregressive unroll"]
    AENC --> PRED
    PRED --> ZHAT["Predicted States z_hat"]

    Z --> PCOST["Prediction Cost<br/>(SquareLossSeq)"]
    ZHAT --> PCOST
    PCOST --> PLOSS["Prediction Loss"]

    RLOSS --> TOTAL["Total Loss = rloss + ploss"]
    PLOSS --> TOTAL
```

### 3. Goal-Conditioned MPC Planning Loop (`ac_video_jepa`)

During planning (`eb_jepa/planning.py`), `GCAgent` encodes both the current observation $s_0$ and target goal observation $s_g$, then uses `MPPIPlanner` or `CEMPlanner` to optimize an action sequence over `plan_length` steps purely in latent space.

```mermaid
sequenceDiagram
    participant Env as DotWall Environment
    participant Agent as GCAgent
    participant Opt as Planner (MPPI / CEM)
    participant WM as JEPAbase (Encoder + Predictor)
    participant Obj as ReprTargetDistMPCObjective

    Env->>Agent: goal_img
    Agent->>WM: encode(goal_img)
    WM-->>Agent: goal_state_enc (z_g)
    Agent->>Opt: set_objective(z_g)

    loop Until goal reached or steps_left == 0
        Env->>Agent: current obs (s_t)
        Agent->>Opt: plan(obs_tensor, steps_left)
        loop n_iters optimization iterations
            Opt->>Opt: Sample N action trajectories from N(mu, sigma^2)
            Opt->>WM: unroll(obs_init, actions, mode="autoregressive")
            WM-->>Opt: predicted_encs [N, D, H, 1, 1]
            Opt->>Obj: compute MSE distance to z_g
            Obj-->>Opt: trajectory costs
            Opt->>Opt: Select top-K elites & update (mu, sigma)
        end
        Opt-->>Agent: optimized action sequence
        Agent->>Env: step(actions[:num_act_stepped])
    end
```

### 4. Repository Structure

| Path | Role | Key Components |
|------|------|----------------|
| `eb_jepa/jepa.py` | Core JEPA abstractions | `JEPAbase`, `JEPA`, `JEPAProbe` |
| `eb_jepa/architectures.py` | Backbones, predictors & heads | `ResNet5`, `ResUNet`, `ImpalaEncoder`, `StateOnlyPredictor`, `RNNPredictor`, `Projector`, `DetHead`, `InverseDynamicsModel` |
| `eb_jepa/losses.py` | Self-supervised & anti-collapse objectives | `SquareLossSeq`, `VCLoss`, `VC_IDM_Sim_Regularizer`, `VICRegLoss`, `BCS` (SIGReg) |
| `eb_jepa/planning.py` | Model-predictive control & rollout eval | `GCAgent`, `MPPIPlanner`, `CEMPlanner`, `ReprTargetDistMPCObjective`, `main_eval`, `main_unroll_eval` |
| `eb_jepa/image_decoder.py` | Pixel reconstruction probe | `ImageDecoder` |
| `eb_jepa/state_decoder.py` | Agent `(x, y)` coordinate probe | `MLPXYHead` |
| `eb_jepa/nn_utils.py` | Shared NN helpers | `TemporalBatchMixin`, `init_module_weights` |
| `eb_jepa/training_utils.py` | Config, checkpointing & W&B utilities | `load_config`, `save_checkpoint`, `load_checkpoint`, `setup_wandb` |
| `eb_jepa/datasets/` | Benchmarks & data loaders | `MovingMNISTDet`, `two_rooms/` (`DotWall` env & trajectory generators) |
| `examples/` | End-to-end training recipes & SLURM | `image_jepa/`, `video_jepa/`, `ac_video_jepa/`, `launch_sbatch.py` |
| `tests/` | Unit & equivalence tests | `planning_test.py`, `test_jepa_output_formats.py`, `test_loss_equivalences.py` |

---

## 📚 Examples

### [Image JEPA](examples/image_jepa/README.md)

Self-supervised representations from unlabeled images on CIFAR-10, evaluated on classification.

![Image JEPA Architecture](examples/image_jepa/assets/arch_figure.png)

### [Video JEPA](examples/video_jepa/README.md)

Predict next image representation in a sequence.

![Moving MNIST](examples/video_jepa/assets/viz.png)

### [AC Video JEPA](examples/ac_video_jepa/README.md)

JEPA for world modeling + planning in Two Rooms environment.

| Planning Episode | Task Definition |
|------------------|-----------------|
| <img src="examples/ac_video_jepa/assets/top_randw_agent_steps_succ.gif" alt="Successful planning episode" width="155" /> | <img src="examples/ac_video_jepa/assets/top_randw_state.png" alt="Episode task definition" width="300" /> |
| *Successful planning episode* | *From init to goal state* |

---

## 🚀 Installation

We use [uv](https://docs.astral.sh/uv/guides/projects/) for package management.

```bash
# Install dependencies
uv sync
# Option 1: Activate virtual environment
source .venv/bin/activate
python main.py
# Option 2: Run directly with uv
uv run python main.py
```
If you need conda-specific packages, you can use **Conda + uv**

```bash
# Create conda environment with Python 3.12
conda create -n eb_jepa python=3.12 -y
conda activate eb_jepa
# Install package in editable mode with dev dependencies (pytest, black, isort)
uv pip install -e . --group dev
```

Add these to your `~/.bashrc` for persistent configuration.

```bash
# Required for SLURM jobs to find datasets
export EBJEPA_DSETS=/path/to/eb_jepa/datasets
# Optional: Directory for checkpoints and logs
export EBJEPA_CKPTS=/path/to/checkpoints
```



---

## 🏋️ Training

### Quick Start

```bash
# Local training
python -m examples.{image_jepa,video_jepa,ac_video_jepa}.main
```
> Our default configs are tuned for H100 GPUs. With older GPUs (e.g., A100, V100), you may need to reduce batch size to fit in memory.

### 📂 Folder Structure

All experiments use a unified folder structure:

```
checkpoints/
└── {example_name}/
    ├── dev_2026-01-16_00-10/                 # Single/local runs (dev_ prefix)
    │   └── {exp_name}_seed1/
    │
    ├── sweep_2026-01-16_00-10/         # Auto-named 3-seed sweep
    │   ├── {exp_name}_seed1/
    │   ├── {exp_name}_seed1000/
    │   └── {exp_name}_seed10000/
    │
    └── sweep_my_experiment/            # Custom-named sweep
        └── ...
```

`{exp_name}` encodes key hyperparameters to avoid folder collisions, e.g.:
- **image_jepa**: `resnet_vicreg_proj_bs256_ep300_ph2048_po2048_std1.0_cov80.0`
- **video_jepa**: `resnet_bs64_lr0.001_std10.0_cov100.0`
- **ac_video_jepa**: `impala_cov8_std16_simt12_idm1`

<details>
<summary><span style="font-size: 1.17em; font-weight: bold;">🖥️ SLURM Launcher (optional)</span></summary>

| Command | Description |
|---------|-------------|
| `--example {name}` | Choose: `image_jepa`, `video_jepa`, `ac_video_jepa` |
| `--fname {path}` | Run the sweep specified in the config at `{path}` |
| `--single` | Launch single job (dev mode) |
| `--sweep {name}` | Custom sweep name |
| `--array-parallelism {N}` | Limits the maximum number of concurrent jobs to `N` |
| `--full-sweep` | Full hyperparameter sweep from config |
| `--use-wandb-sweep` | Enable wandb sweep UI |

```bash
# 3 seeds with wandb averaging (recommended)
python -m examples.launch_sbatch --example image_jepa --fname examples/image_jepa/cfgs/default.yaml

# Custom sweep name
python -m examples.launch_sbatch --example image_jepa --fname examples/image_jepa/cfgs/default.yaml --sweep my_experiment

# Single job
python -m examples.launch_sbatch --example image_jepa --fname examples/image_jepa/cfgs/default.yaml --single

# Full hyperparameter sweep
python -m examples.launch_sbatch --example image_jepa --fname examples/image_jepa/cfgs/default.yaml --full-sweep

# With wandb sweep UI for hyperparameter analysis
python -m examples.launch_sbatch --example image_jepa --fname examples/image_jepa/cfgs/default.yaml --use-wandb-sweep
```

Replace `image_jepa` with `ac_video_jepa` or `video_jepa` for other examples.

**Full Sweep Configuration:** The `--full-sweep` flag reads the `sweep.param_grid` section from the example's YAML config file (e.g., `examples/image_jepa/cfgs/default.yaml`). Without this flag, only a 3-seed sweep is launched. To customize sweep parameters, edit the `sweep` section in the config:

```yaml
# Example: examples/image_jepa/cfgs/default.yaml
sweep:
  param_grid:
    loss.cov_coeff: [0.1, 1.0, 10.0, 100.0]
    loss.std_coeff: [1.0, 10.0]
    meta.seed: [1, 1000, 10000]
```

### Wandb Seed Averaging

Runs with the same hyperparameters but different seeds share the same wandb run name, enabling automatic averaging:

1. Go to wandb web UI → Runs table
2. Click **"Group by"** → select **"Name"**
   → Groups runs with identical hyperparameters (different seeds) together

To filter runs from a specific sweep:
3. Click **"Filter"** → **"Group"** → select your sweep name

For detailed wandb sweep analysis (parallel coordinates, hyperparameter importance):
1. Use `--use-wandb-sweep` flag when launching
2. Go to wandb web UI → left pane → **"Sweeps"** → click your sweep name

**SLURM Configuration:** To customize SLURM parameters (partition, account, memory, etc.), edit the `SLURM_DEFAULTS` dictionary at the top of `examples/launch_sbatch.py`.

</details>

## 🧪 Running test cases

Libraries added to eb_jepa [must have their own test cases](/tests/). To run the tests:

```bash
# With uv sync installation
uv run pytest tests/
# With conda + uv installation (no .venv created)
pytest tests/
```

## 👩‍💻 Development

Before contributing, please format your code with the following tools:

```bash
# Remove unused imports
autoflake --remove-all-unused-imports -r --in-place .
# Sort imports
python -m isort eb_jepa examples tests
# Format code
python -m black eb_jepa examples tests
```

## 📚 Citing EB-JEPA

If you find this repository useful, please consider giving a ⭐ and citing:

```bibtex
@misc{terver2026lightweightlibraryenergybasedjointembedding,
      title={A Lightweight Library for Energy-Based Joint-Embedding Predictive Architectures},
      author={Basile Terver and Randall Balestriero and Megi Dervishi and David Fan and Quentin Garrido and Tushar Nagarajan and Koustuv Sinha and Wancong Zhang and Mike Rabbat and Yann LeCun and Amir Bar},
      year={2026},
      eprint={2602.03604},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2602.03604},
}
```

## 📄 License

EB-JEPA is Apache licensed. See [LICENSE](LICENSE.md).
