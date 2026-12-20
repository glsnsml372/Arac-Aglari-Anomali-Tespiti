# Multi-Feature Fusion for Anomaly Detection in Vehicular Networks (RoBERTa + TCN + TabLLM)

This repository contains the reproduction of the A-CIDS architecture (Frimpong et al., 2025) and our experimental extension integrating **TabLLM** intermediate embeddings into a triple-fusion pipeline (**RoBERTa + TCN + TabLLM**) for anomaly detection in vehicular fog computing networks.

## Reference Paper
- **Frimpong et al.** (2025). *An adaptive collaborative intrusion detection system for vehicular fog computing networks*. Engineering Applications of Artificial Intelligence, Vol. 158, Article 111563. DOI: `10.1016/j.engappai.2025.111563`

## Project Scope & Experiments
All experiments strictly follow the **original train-test protocol** and temporal/vehicle-based ordering of the reference paper. Preprocessing steps (scaling, UMAP, VAE) are fitted **only on the training split** to prevent data leakage.

| Experiment | Feature Extraction Branches | Purpose |
| :--- | :--- | :--- |
| **M1 (Baseline)** | RoBERTa + TCN | Reproduce original A-CIDS |
| **M2** | RoBERTa + TabLLM | Measure TabLLM contribution without TCN |
| **M3** | TCN + TabLLM | Measure TabLLM contribution without RoBERTa |
| **M4 (Proposed)** | RoBERTa + TCN + TabLLM | Evaluate triple-fusion performance |

## Team & Responsibilities
- **Gülşen İsmailoğlu:** Literature review (A-CIDS, RoBERTa, TCN), original train-test protocol & split generation (`src/data_prep/`), M1 reproduction (`src/models/roberta_tcn/`), fixed UMAP/VAE/FEIF integration & M3 experiment, 3-level comparison tables, pipeline documentation, IEEE paper (*Introduction, Related Work, Experimental Setup, References*).
- **Gülsüm Aydın:** Literature review (TabLLM & triple fusion), tabular serialization (`src/serialization/`), TabLLM intermediate embedding extraction (`src/models/tabllm/`), M2 & M4 experiments, evaluation metrics (Precision, Recall, F1, Macro-F1, FPR, inference time), IEEE paper (*Proposed Method, Results and Discussion, architecture diagram*).

## Repository Structure
- `configs/` — Shared hyperparameters, random seeds, and paths
- `data/splits/` — Fixed train/validation/test split indices used across M1–M4
- `src/data_prep/` — Data loading and leakage-free splitting
- `src/serialization/` — Tabular-to-text conversion for TabLLM
- `src/models/` — Branch implementations (`roberta_tcn`, `tabllm`)
- `src/fusion/` — Feature alignment, normalization, UMAP, VAE, FEIF
- `src/evaluation/` — Metric calculations, inference time, comparison outputs
- `experiments/` — Scripts to run M1, M2, M3, and M4
- `results/` — Confusion matrices, metrics CSVs, and plots
- `paper/` — 4-page IEEE conference paper source files and figures

## Setup & Reproduction
```bash
git clone [https://github.com/glsnsml372/Arac-Aglari-Anomali-Tespiti.git](https://github.com/glsnsml372/Arac-Aglari-Anomali-Tespiti.git)
cd Arac-Aglari-Anomali-Tespiti
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Hardware & Software Environment
- **Gülşen İsmailoğlu:** Windows, Python 3.12+, Intel Core i7, NVIDIA RTX 4060
- **Gülsüm Aydın:** Windows, Python 3.12+, Intel Core i5, NVIDIA RTX 3050
- **Random Seed:** `42` (or the value specified in the reference paper)
