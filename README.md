# UrbanFloodBench — Spatio-Temporal GNN for Urban Flood Forecasting

Graph neural network models that forecast **water levels across an urban drainage network**. The network has underground pipes (**1D nodes**) and the street surface (**2D nodes**), and the models predict both, timestep by timestep, from rainfall alone.

Built for the **UrbanFloodBench** challenge. The notebooks are designed to run on Kaggle GPUs.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![PyG](https://img.shields.io/badge/PyTorch%20Geometric-3C2179)
![Kaggle](https://img.shields.io/badge/Kaggle-notebooks-20BEFF?logo=kaggle&logoColor=white)

---

## The problem

| | |
|---|---|
| **Input** | Static node/edge features (elevation, pipe diameter, roughness, slope…), the first 10 "warm-up" timesteps of every dynamic variable, then **rainfall only** |
| **Output** | `water_level` for every 1D and 2D node at every timestep after the warm-up |
| **Networks** | Two different urban models: Model 1 (17 pipe nodes, ~3.7k surface cells) and Model 2 (198 pipe nodes, ~4.3k surface cells) |
| **Metric** | Standardized RMSE (RMSE ÷ std), averaged so that 1D and 2D nodes, every event, and both models count **equally** |

Because the network is a graph and the target evolves over time, this is a **spatio-temporal graph forecasting** problem with long autoregressive rollouts. Error accumulation is the main difficulty.

## Approach

```
Static + dynamic features ─► Node/edge encoders ─► Heterogeneous GNN ─► GRU (per node) ─► Δ water level
                                                   1D↔1D, 2D↔2D, 1D↔2D                       │
                         ▲───────────────────────── autoregressive feedback ─────────────────┘
```

- **Heterogeneous graph**: separate edge types for pipe links, surface links, and the 1D↔2D coupling (manholes)
- **Delta targets**: predict the *change* in depth above invert/ground elevation, not the absolute level
- **Scheduled sampling**: teacher forcing decays to zero over training, so the model learns to recover from its own errors
- **Multi-step loss**: 1-, 5- and 10-step horizons, weighted 1.0 / 0.5 / 0.25
- **Metric-aligned loss**: 1D and 2D losses are normalized separately, matching the evaluation
- **Memory-safe training**: events are streamed from disk one at a time, with gradient accumulation
- **Physics-residual hybrid** (Approach 4): a simple diffusion/coupling/rainfall baseline predicts the bulk change, and a Heterogeneous Graph Transformer (HGT) learns the residual correction

## Notebooks

Run them in this order:

| # | Notebook | What it does |
|---|---|---|
| 1 | `eda-on-the-urban-flood-data-ipynb.ipynb` | Exploratory data analysis: graph structure, feature distributions, rainfall/water-level dynamics |
| 2 | `urbanfloodbench-seperate-tensors.ipynb` | Preprocessing: feature engineering, train-only normalization, and one tensor file per event (`static_tensors.pt`, `event_*.pt`) |
| 3 | `training-notebook-flood-final (1).ipynb` | Trains the **HeteroGNN-GRU** for each model and writes `best_model_{id}.pt` and `submission.csv` |
| 3b | `training-notebook-flood-physics-residual-hybrid.ipynb` | Alternative: **physics-residual HGT** model, with an automatic low-VRAM profile for GPUs under 20 GB |

Design notes:

- [`COMPETITION_ANALYSIS.md`](COMPETITION_ANALYSIS.md): problem breakdown, metric deep-dive and data architecture
- [`WINNING_STRATEGY.md`](WINNING_STRATEGY.md): full modelling strategy and the reasoning behind each choice

## How to run

### On Kaggle (recommended)

1. Create a Kaggle notebook and attach the **UrbanFloodBench** dataset (the notebooks expect it at `/kaggle/input/datasets/jiayulim/urbanfloodbench`).
2. Enable a **GPU** accelerator.
3. Run the preprocessing notebook. Save its output (`/kaggle/working/preprocessed`) as a Kaggle dataset.
4. Attach that dataset to a training notebook. Update `PREP_ROOT` in the config cell if your dataset path differs, then run all cells.
5. `submission.csv` and the model checkpoints are written to `/kaggle/working/`.

### Locally

```bash
git clone https://github.com/Abdull-Moizz/UrbanFloodBench.git
cd UrbanFloodBench
pip install torch torch_geometric pandas numpy pyarrow tqdm matplotlib seaborn jupyter
jupyter notebook
```

Then change the `DATA_ROOT`, `PREP_ROOT` and `OUT_DIR` paths at the top of each notebook to point at your local copy of the dataset. The full dataset is about **18 GB**, and you need a CUDA GPU for reasonable training times.

## Key hyperparameters (HeteroGNN-GRU)

| Parameter | Value |
|---|---|
| Hidden / GRU dim | 64 / 64 |
| GNN layers | 2 |
| Epochs | 30 |
| Learning rate | 3e-4 (gradient clipping 1.0) |
| Gradient accumulation | 4 events |
| Scheduled-sampling decay | 20 epochs |
| Validation | last 8 training events (time-ordered hold-out) |

## Tech stack

PyTorch · PyTorch Geometric · NumPy · pandas · Matplotlib / Seaborn · Kaggle GPU notebooks

## Author

**Abdul Moiz**: [GitHub](https://github.com/Abdull-Moizz) · [LinkedIn](https://www.linkedin.com/in/abdul-moiz-333027374/)
