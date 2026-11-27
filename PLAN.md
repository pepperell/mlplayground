# Machine Learning Playground — Project Plan

An application for experimenting with neural network architectures — fully connected (MLP), CNN, RNN, and others — on small datasets, with training visualization and side-by-side comparison of runs.

## Goals

- Build, train, and compare different architectures through a common interface, so trying a new model or dataset is a config change, not a rewrite.
- Make training dynamics visible: loss/accuracy curves, decision boundaries, feature maps, generated text, latent spaces.
- Keep every experiment reproducible and comparable: each run records its config, seed, metrics, and checkpoints.
- Run the same code in both environments: this dev machine is CPU-only, but the app will also run on an **NVIDIA RTX 4060 Ti 16GB** (Ada, sm_89). Device selection is automatic (`cuda` when available), every config runs on both, and size presets let the GPU machine scale up to full datasets and bigger models.

## Recommended stack

| Choice | Recommendation | Why |
|---|---|---|
| Language / framework | Python + PyTorch (CPU build) | Dominant ML ecosystem; dynamic graphs suit experimentation; all target architectures are natural in it |
| UI | CLI + config files first, then a Streamlit dashboard | CLI proves the pipeline; Streamlit gives an interactive playground UI with minimal code |
| Experiment tracking | Local run folders (JSON/CSV) + TensorBoard | Zero accounts, zero servers; TensorBoard gives free live curves |
| Config format | YAML per experiment | Readable, diffable, easy to copy-and-tweak |
| Tooling | venv, ruff, pytest | Standard, lightweight |
| Hardware | Auto device selection: CPU here, CUDA on the 16GB GPU machine | One codebase and one config format; the GPU unlocks full datasets, larger models, and mixed precision |

### Software requirements (versions verified Nov 2026)

- **NVIDIA driver** (GPU machine only) — latest Game Ready or Studio driver; must be ≥ the 580 branch for CUDA 13 wheels, which any current driver clears easily. This is the only NVIDIA download needed.
- **CUDA Toolkit / cuDNN** — **none**. Do not install these separately: the PyTorch wheels bundle the CUDA runtime and cuDNN. The standalone toolkit is only for compiling custom CUDA extensions, which this project doesn't do.
- **Python 3.14** — on both machines (already installed here). PyTorch has shipped 3.14 wheels (CPU and CUDA) since ~2.9/2.10. Fallback: Python 3.13 from python.org, installed side by side, if a wheel ever fails to resolve.
- **PyTorch** — latest stable (2.15.x as of late Oct 2026). The RTX 4060 Ti (sm_89) is fully covered by all current builds. Wheel flavor per machine: `cu130` (current stable CUDA build; `cu132` also fine) on the GPU machine, `cpu` here. Avoid `cu126` — those wheels end at PyTorch 2.15.
- **torchvision** — matching version from the same index as torch (torchaudio only if audio experiments get added).
- **tensorboard** — live training curves.
- **streamlit** — the Phase 5 dashboard.
- **matplotlib** — static plots (decision boundaries, feature maps, latent spaces).
- **numpy** — arrays everywhere; also the Phase 6 from-scratch track.
- **pyyaml** — experiment configs.
- **ruff**, **pytest** — lint and tests (dev only).

All of these install latest-from-PyPI with no version pins, except torch/torchvision which come from the PyTorch index URL above. `requirements.txt` holds everything except torch/torchvision, which are installed with the explicit index URL per machine.

### Environment setup (venv)

Each machine gets its own virtual environment inside the project — a private Python copy in `.venv/` so nothing touches the system Python. One-time setup per machine:

```powershell
cd c:\Andy\MachineLearningPlayground
py -3.14 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# torch: pick the line for the machine you're on
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu     # this machine (CPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130   # GPU machine (RTX 4060 Ti)

pip install -r requirements.txt
```

Rules and notes:

- `.venv/` is per machine and **gitignored** — never copied between machines or committed; recreate it from `requirements.txt` instead. It's also the only place the two environments differ (CPU vs. CUDA torch wheel).
- In VS Code, run "Python: Select Interpreter" once and pick the `.venv` interpreter; the editor and its terminals then use it automatically.
- If the 3.13 fallback is ever needed: install Python 3.13 from python.org (it coexists with 3.14; `py -0p` lists both) and create the venv with `py -3.13 -m venv .venv`.
- Verify the GPU machine after setup:
  `python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"`
  — expect `True` and the card name.

## Architecture

```
MachineLearningPlayground/
├── pyproject.toml           # package metadata, deps, ruff/pytest config
├── mlplay/
│   ├── datasets/            # dataset registry
│   │   ├── synthetic.py     # spirals, moons, XOR, sine waves (instant, no download)
│   │   ├── vision.py        # MNIST, FashionMNIST, CIFAR-10 (torchvision)
│   │   └── text.py          # tiny Shakespeare (char-level), name-origin classification
│   ├── models/              # model zoo — all expose a common build interface
│   │   ├── mlp.py           # configurable fully connected net
│   │   ├── cnn.py           # simple CNN + small ResNet
│   │   ├── rnn.py           # vanilla RNN / LSTM / GRU
│   │   ├── transformer.py   # small encoder (classification) + decoder (char LM)
│   │   └── autoencoder.py   # AE and VAE
│   ├── training/
│   │   ├── trainer.py       # task-agnostic loop: metrics, checkpoints, early stopping
│   │   ├── device.py        # device resolution (auto/cpu/cuda), AMP policy, DataLoader tuning
│   │   └── callbacks.py     # logging, TensorBoard, LR scheduling hooks
│   ├── experiments/
│   │   ├── config.py        # YAML schema: model + dataset + optimizer + seed
│   │   └── runner.py        # runs an experiment, writes runs/<timestamp>-<name>/
│   ├── viz/                 # curves, confusion matrix, decision boundaries,
│   │                        #   feature maps, latent spaces, text sampling
│   └── app/                 # Streamlit dashboard (Phase 5)
├── configs/                 # ready-made experiment YAMLs (one per demo)
├── runs/                    # outputs: config copy, metrics.csv, checkpoints (gitignored)
├── tests/
└── notebooks/               # optional scratch space
```

### Core concepts

- **Model registry** — each model registers a name and a config dataclass; the runner builds any model by name. Adding an architecture means one file and one registration line.
- **Dataset registry** — each dataset declares its input shape and task type (`classification`, `regression`, `sequence`, `generation`). The trainer picks loss and metrics from the task type, so models and datasets mix freely when shapes are compatible.
- **Run artifacts** — every run gets its own folder containing the resolved config, seed, per-epoch `metrics.csv`, best/last checkpoints, and TensorBoard events. Comparing experiments means overlaying any set of run folders.
- **Device abstraction** — every config says `device: auto` by default, which resolves to CUDA when available, else CPU. The trainer owns moving model and batches to the device, automatic mixed precision (AMP) on CUDA, and DataLoader tuning (`pin_memory`, `num_workers`). Checkpoints are saved device-agnostic and loaded with `map_location`, so a model trained on the GPU machine opens on this one and vice versa. The run folder records which device and torch build produced it.
- **Size presets** — configs take a `size` preset (`small` for CPU iteration, `large` for the GPU) that scales batch size, model width/depth, and epochs, so the same experiment file is useful on both machines without maintaining parallel configs.

## Phases

### Phase 0 — Scaffolding
venv + dependencies per the "Environment setup" section above, `requirements.txt`, package layout, `git init` + `.gitignore` (excluding `runs/` and dataset downloads), ruff, one smoke test. Includes `device.py` and a `python -m mlplay info` command that reports the detected device, torch build, and (on the GPU machine) VRAM. **Done when:** `pytest` passes and `python -m mlplay info` prints the right device on this machine.

### Phase 1 — MLP end-to-end (proves the whole pipeline)
MLP model, synthetic datasets + MNIST, the Trainer (device handling and AMP built in from the start), the YAML config schema, and the CLI: `python -m mlplay train configs/mlp_mnist.yaml`. Run folder artifacts and loss/accuracy curves. Decision-boundary plots for the 2D synthetic datasets. **Done when:** MNIST MLP reaches ~97% test accuracy and the run folder contains curves, config, and checkpoint; the same config later runs unchanged on the GPU machine.

### Phase 2 — CNN
SimpleCNN with configurable conv stacks plus a small ResNet; FashionMNIST and CIFAR-10 (with a `subset` flag for CPU iteration — full CIFAR-10 is a comfortable GPU job). Visualizations: first-layer filters, feature maps for a sample image, confusion matrix. **Done when:** CNN beats the MLP on FashionMNIST and feature-map plots render.

### Phase 3 — RNN
Vanilla RNN, LSTM, and GRU behind one config switch. Two tasks: sequence classification/prediction (e.g., sine-wave forecasting or name-origin classification) and a char-level language model on tiny Shakespeare with temperature-controlled text sampling. **Done when:** generated text is recognizably Shakespeare-ish and LSTM vs. vanilla RNN loss curves can be compared.

### Phase 4 — Others: Transformer and Autoencoder
Small transformer encoder for classification and decoder for the char LM (direct comparison against the Phase 3 RNN on the same data). The `large` preset can afford a genuinely deeper transformer on the GPU — 16GB VRAM fits far more than this project needs. AE and VAE on MNIST with 2D latent-space visualization and reconstruction grids. Optional stretch: a tiny GAN. **Done when:** transformer vs. LSTM comparison runs from two configs, and the VAE latent space plot shows digit clusters.

### Phase 5 — Streamlit dashboard
Interactive app: pick dataset/model/hyperparameters from dropdowns, launch a run, watch live curves, browse and compare past runs, and view each architecture's visualizations (decision boundaries, feature maps, latent spaces, a text-generation box for the LMs). **Done when:** a full experiment can be run and compared without touching the CLI.

### Phase 6 — Stretch ideas (pick as interest dictates)
- From-scratch NumPy MLP with manual backprop, validated against the PyTorch version (great for understanding).
- Hyperparameter sweeps (grid/random) with a sweep results table — much more attractive once the GPU machine is in play.
- `torch.compile` and AMP on/off benchmarking on the GPU machine, with a speedup table per architecture.
- ONNX export; optimizer/LR-schedule comparison presets; dropout & batch-norm ablation configs.

## Testing strategy

- Shape tests: every registered model does a forward pass on a dummy batch for each compatible dataset spec.
- One-batch overfit test per architecture: the model must memorize 32 samples in a few hundred steps — the cheapest way to catch broken training loops.
- Dataset tests: registry entries return correct shapes, splits, and task types.
- All tests CPU-fast (seconds, not minutes) so the suite runs on every change.

## Risks and constraints

- **Two environments (CPU dev box, 16GB-VRAM GPU box):** everything must stay runnable on CPU via `small` presets and subset flags so development here never blocks, while `large` presets exploit the GPU. The main trap is code that silently assumes CUDA — so tests always run on CPU, and device access goes through `device.py` only. 16GB VRAM is ample for everything in scope; out-of-memory handling can stay simple (fail with a clear message suggesting a smaller batch size).
- **Python 3.14 wheels:** verified available (CPU and CUDA) as of Nov 2026; if a resolve ever fails, fall back to a 3.13 venv.
- **Scope creep in the dashboard:** keep Streamlit thin — all logic lives in `mlplay/`, the app only calls it. That keeps CLI and UI from diverging.
