# 🛡️ Graph-Based Phishing URL Detection

A multi-version, research-grade phishing URL detection system that evolves from a single GAT model into a **5-model stacking ensemble** with a CNN character embedding learner, GNN graph encoder, and Stochastic Weight Averaging meta-learner — plus a full **GNN architecture benchmark** across 6 architectures.

---

## 📌 Project Overview

| Version | Approach | Key Change |
|---|---|---|
| **v1** | Basic features + simple classifier | Baseline (Acc ≈ 0.934) |
| **v2** | Expanded features | +TLD risk, path stats (Acc ≈ 0.942) |
| **v3** | GAT + cross-validation | Graph attention, focal loss (Acc ≈ 0.949) |
| **v4a** | CNN + stacking ensemble | Root-cause fix for 141 evasive FN URLs |
| **v4b** | SWA + 5 base models + GAT | Fbeta threshold, wider MLP, SWA |
| **GNN Benchmark** | 6 GNN architectures compared | GraphSAGE · GAT · GIN · EdgeConv · APPNP · ResGCN |

The core insight across iterations: **AUC ≈ 0.99 means the model ranks correctly; the problem is feature coverage of lexically evasive phishing URLs.** Each version targets a specific residual failure mode rather than tuning hyperparameters blindly.

---

## 🏗️ System Architecture (v4)

```
Raw CSV (URL + domain + label)
        │
        ▼
 Feature Engineering (38+ features across 4 generations)
        │
        ├──── TF-IDF (char 2-8gram + word 1-3gram)
        │
        ├──── 5-Fold OOF Stacking
        │       ├── XGBoost
        │       ├── LightGBM (DART)
        │       ├── CatBoost          ← new in v4
        │       ├── ExtraTrees        ← new in v4
        │       └── Calibrated LR on TF-IDF
        │
        ├──── GNN (URL–Domain bipartite graph)
        │       └── GAT (4-head attention) / GraphSAGE / GIN / ...
        │
        └──── CNN character embedding  ← new in v4a
                └── 3-branch parallel conv (kernel 3/5/7)
                    → global max pool → sigmoid

        All OOF predictions + interaction terms
        ↓
   22-dim Meta Feature Matrix
        ↓
   Meta-MLP (512→256→128→64→1)
   + Focal Loss (α=0.65, γ=2.0)
   + SWA (Stochastic Weight Averaging)   ← new in v4b
   + CosineAnnealingWarmRestarts
        ↓
   Fbeta(β=0.8) threshold on OOF
        ↓
   Final binary predictions
```

---

## 📁 Project Structure

```
phishing-detection/
│
├── phishing_6.ipynb                       # v3 — GAT with 5-fold CV (single model)
├── phishing2_1.ipynb                      # v4 — Full stacking ensemble + GNN benchmark
│
├── final_lexigraphical_dataset.csv        # Input dataset (required)
│
├── results/
│   ├── gnn_comparison_results.csv         # GNN benchmark metrics table
│   ├── final_graph_dataset_with_predictions.csv
│   └── cv_fold_results.csv
│
├── models/
│   ├── phishing_gat_model.pt
│   ├── gnn_best_model.pt
│   └── feature_scaler.pkl
│
└── plots/
    ├── plot_roc_v4.png
    ├── plot_pr_v4.png
    ├── plot_cm_v4.png
    ├── plot_threshold_v4.png
    ├── plot_version_comparison_v4.png
    ├── plot_base_model_diversity.png
    ├── plot_gnn_comparison.png
    ├── plot_gnn_roc_all.png
    ├── plot_gnn_loss_curves.png
    ├── plot_gnn_fpr_fnr.png
    ├── plot_gnn_speed_accuracy.png
    └── plot_gnn_best_cm.png
```

---

## ✨ Features

### Feature Generations (38 hand-crafted + dataset passthrough)

**Base (v1–v2, 8 features)**
URL length, digit/special char counts, Shannon entropy, digit ratio, entropy×special randomness, subdomain count, brand keyword presence.

**v2 additions (10 features)**
TLD risk flag, path depth, longest digit run, vowel ratio, `@` symbol, IP in URL, hex encoding, punycode, domain length, domain entropy.

**v3 additions (10 features)**
Query param count, executable extension in path, repeat character ratio, longest token, double slash count, HTTPS flag, dot count, URL depth, TLD length, suspicious port detection.

**v4 additions (10 new features — target evasive phishing)**

| Feature | What it catches |
|---|---|
| `token_mean_len` | Obfuscated path segments (high average token length) |
| `token_std_len` | Irregular segment length distribution |
| `token_max_len` | Same as longest token but via stats pipeline |
| `consonant_ratio` | Random-looking strings have abnormally high consonant ratio |
| `letter_ratio` | Numeric-heavy URLs score low |
| `symbol_density` | Excessive non-alphanumeric symbols (excluding `./-_`) |
| `query_key_entropy` | Random query parameter keys = likely phishing |
| `path_segment_count` | Unusually deep paths |
| `suspicious_word_count` | Urgency/reward keywords (`free`, `verify`, `alert`, …) |
| `tld_risk_score` | 3-level ordinal TLD risk (0/1/2) vs binary flag in v3 |

**Dataset passthrough columns (when available)**
`brand_sim`, `special_char_ratio`, `char_diversity`, `conf_cnt`, `has_conf`, `has_zwc`, `has_rtl`, `has_pctenc`, `mix_scr`, `comb_marks`, `contains_cred_word`, `contains_fin_word`, `contains_urgent_word`

---

## 🤖 Models

### Base Learners (OOF Stacking)

| Model | Configuration |
|---|---|
| **XGBoost** | 1200 trees, depth=5, lr=0.015, `scale_pos_weight`, AUC-PR eval |
| **LightGBM** | 1200 trees, 63 leaves, DART boosting, `drop_rate=0.1` |
| **CatBoost** | 800 iters, depth=6, class-weighted Logloss *(new in v4)* |
| **ExtraTrees** | 400 trees, balanced class weight *(new in v4)* |
| **TF-IDF + LR** | char (2–8)-gram + word (1–3)-gram, 68K features, calibrated sigmoid |
| **CNN** | 3-branch parallel conv (kernels 3/5/7), char embedding dim=32, 128 filters *(v4a)* |
| **GNN** | See GNN section below |

### CNN Character Embedding (v4a)

Encodes each URL as a sequence of character indices (vocab of 62 chars, max length 200). Three parallel convolution branches with kernel widths 3, 5, and 7 detect local sub-string patterns at different scales. Global max pooling + concat + dropout + sigmoid. Specifically designed to catch the ~141 lexically evasive phishing URLs that passed all hand-crafted checks in v3.

### GNN (v4)

A URL–Domain bipartite graph is constructed. URL nodes use the 38-feature vector; domain nodes use the mean features across all URLs they host. The GNN propagates phishing signals across the graph — a domain hosting many phishing URLs influences all URLs in its neighbourhood.

**Default: GAT (Graph Attention Network)**
```
GATConv(in → 32, heads=4, concat=True)  → BN + ELU   [hidden=128]
GATConv(128 → 32, heads=4, concat=True) → BN + ELU   [hidden=128]
GATConv(128 → 64, heads=1, concat=False)→ BN + ELU + skip residual
Linear(64 → 2)
```

### Meta-MLP (v4b)

Takes a 22-dimensional meta feature matrix built from all base model OOF predictions and interaction terms, and produces the final phishing probability.

```
Linear(22→512) + LayerNorm + GELU + Dropout(0.35)
Linear(512→256) + LayerNorm + GELU + Dropout(0.25)
Linear(256→128) + LayerNorm + GELU + Dropout(0.15)
Linear(128→64)  + GELU
Linear(64→1)    + Sigmoid
```

Trained with **Focal Loss (α=0.65, γ=2.0)** and **SWA** starting at epoch 300/400 — averaging weights across the final 25% of training to find a flatter loss minimum.

---

## 🔬 GNN Architecture Benchmark

`phishing2_1.ipynb` includes a standalone benchmark comparing **6 GNN architectures** as drop-in replacements for the GNN slot in the ensemble, with all other components held constant.

### Architectures

| Architecture | Aggregation | Key Property |
|---|---|---|
| **GraphSAGE** | Mean | Fast, inductive, robust baseline |
| **GAT** | Learned attention (4 heads) | Weights neighbours by relevance |
| **GIN** | Sum + learnable ε | Maximum expressive power (WL-test equivalent) |
| **EdgeConv** | Max over edge features (xᵢ − xⱼ) | Captures feature *difference* between URL and domain |
| **APPNP** | Personalised PageRank (K=10, α=0.15) | Separates transformation from propagation; resists over-smoothing |
| **ResGCN** | GCN with residual blocks (6 layers) | Deep propagation without vanishing gradient |

### When to Choose

- **GraphSAGE** → Production deployment or inductive inference on new nodes
- **GAT** → Heterogeneous neighbourhoods (mix of benign + phishing under same domain)
- **GIN** → Structural pattern detection (URL template families)
- **EdgeConv** → URLs that deviate sharply from their domain's average feature profile
- **APPNP** → Deep graphs needing many-hop propagation
- **ResGCN** → When depth matters and graph signal is noisy

The benchmark outputs a full comparison table (`gnn_comparison_results.csv`) and 6 diagnostic plots, including FPR vs FNR scatter and a speed/accuracy bubble chart.

---

## 📐 Meta Feature Matrix (22 dimensions)

```python
[xgb, lgbm, cat, et, lr, gnn,          # 6 raw base probabilities
 xgb×lgbm, xgb×gnn, lr×gnn, cat×et,   # 4 pairwise products
 mean5, (lr+gnn)/2, (xgb+lgbm+cat)/3, # 3 averages
 std5, max5, min5,                      # 3 spread signals
 |xgb−lr|, |lgbm−gnn|, |cat−et|,      # 3 disagreement signals
 vote_count,                            # models voting ≥0.5
 xgb×lgbm×cat,                         # triple agreement
 gnn×mean5]                             # graph × tabular interaction
```

---

## 📉 Root Cause Analysis & Threshold Evolution

### v3 → v4 Diagnosis

From v3 plots: AUC=0.9856, AP=0.9871 — scores were perfectly ranked. The bottleneck was not model capacity but **feature coverage**:

- **141 false negatives** — phishing URLs that passed all hand-crafted checks (evasive lexical structure)
- **FNR=0.071** inflated because threshold was set at t=0.535 (PR-curve max), which was 4.5 points past the FPR/FNR crossover at t=0.49
- **Focal loss α=0.6** wasn't aggressive enough for recall bias

### v4 Fixes

| Problem | Fix |
|---|---|
| 141 evasive FN URLs | CNN character model + 10 new lexical features |
| Threshold 4.5pt too high | EER threshold (v4a): minimise \|FPR − FNR\| |
| Recall too low | Focal loss α raised: 0.6 → 0.72 (v4a) / 0.65 (v4b) |
| Class imbalance in GNN | Weighted cross-entropy in GAT training |
| Meta-MLP generalisation | SWA (Stochastic Weight Averaging) |
| Abrupt LR drops | CosineAnnealingWarmRestarts (T₀=80, T_mult=2) |
| Threshold metric | Fbeta(β=0.8) on OOF — balances FNR reduction with precision |

### Version Performance Trajectory

| Version | Accuracy | FPR | FNR |
|---|---|---|---|
| v1 | 0.93375 | 0.058 | 0.074 |
| v2 | 0.94225 | 0.040 | 0.076 |
| v3 | 0.94925 | 0.0308 | 0.0709 |
| v4 target | > 0.955 | < 0.025 | < 0.060 |

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/phishing-detection.git
cd phishing-detection
```

### 2. Install dependencies

```bash
pip install torch torchvision
pip install torch_geometric
pip install torch-scatter torch-sparse torch-cluster torch-spline-conv \
    -f https://data.pyg.org/whl/torch-<TORCH_VERSION>+<CUDA_VERSION>.html

pip install xgboost lightgbm catboost
pip install scikit-learn pandas numpy networkx matplotlib seaborn scipy joblib
```

> The notebooks auto-detect `TORCH_VERSION` and `CUDA_VERSION` at runtime.

### 3. Prepare the dataset

Place `final_lexigraphical_dataset.csv` in the working directory (or `/content/` for Colab). Required columns:

| Column | Description |
|---|---|
| `url` | Full URL string |
| `label` | Binary label (0 = benign, 1 = phishing) |

Optional passthrough columns (used if present): `brand_sim`, `has_zwc`, `has_rtl`, `has_pctenc`, `mix_scr`, `comb_marks`, `contains_cred_word`, `contains_fin_word`, `contains_urgent_word`

### 4. Run

**v3 single-model pipeline:**
```bash
jupyter notebook phishing_6.ipynb
```

**v4 full stacking ensemble + GNN benchmark:**
```bash
jupyter notebook phishing2_1.ipynb
```

---

## 📊 Outputs

| File | Description |
|---|---|
| `gnn_comparison_results.csv` | Accuracy, F1, AUC-ROC, AUC-PR, FPR, FNR, params, training time per GNN |
| `plot_roc_v4.png` | ROC curve with operating threshold marked |
| `plot_pr_v4.png` | Precision-Recall curve |
| `plot_cm_v4.png` | Confusion matrix + derived metrics bar chart |
| `plot_threshold_v4.png` | F1/Precision/Recall vs threshold + FPR/FNR crossover |
| `plot_version_comparison_v4.png` | v1→v4 accuracy, FPR, FNR improvement bars |
| `plot_base_model_diversity.png` | OOF std histogram by class + base model correlation heatmap |
| `plot_gnn_comparison.png` | 6-architecture comparison across all metrics |
| `plot_gnn_roc_all.png` | Overlaid ROC curves for all 6 GNNs |
| `plot_gnn_loss_curves.png` | Training loss per epoch per architecture |
| `plot_gnn_fpr_fnr.png` | FPR vs FNR scatter (lower-left = better) |
| `plot_gnn_speed_accuracy.png` | Speed vs AUC bubble chart (bubble = param count) |
| `plot_gnn_best_cm.png` | Confusion matrix of winning GNN architecture |

---

## 🤝 Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you would like to change.

---

## 📄 License

This project is released under the [MIT License](LICENSE).

---

## 🙏 Acknowledgements

- [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/) — GNN primitives (GATConv, SAGEConv, GINConv, GCNConv, APPNP, EdgeConv)
- [XGBoost](https://xgboost.readthedocs.io/), [LightGBM](https://lightgbm.readthedocs.io/), [CatBoost](https://catboost.ai/) — gradient boosting base learners
- Focal Loss: *Lin et al., 2017 — Focal Loss for Dense Object Detection*
- SWA: *Izmailov et al., 2018 — Averaging Weights Leads to Wider Optima and Better Generalization*
- APPNP: *Klicpera et al., 2019 — Predict then Propagate: Graph Neural Networks meet Personalized PageRank*
