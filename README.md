# Cold-Chain Vaccine Spoilage Predictor

A simple, easy-to-understand Data Science project built around **2 core algorithms**:
1. **Multiple Linear Regression** → predicts continuous `potency_loss_pct` (%)
2. **K-Nearest Neighbors (KNN) + ROC-AUC** → classifies `Safe` vs `Spoiled` (with `StandardScaler` preprocessing)

## How to Run
```powershell
# 1. Open & run step-by-step in Jupyter Notebook
python -m jupyter notebook Cold_Chain_Spoilage_Project.ipynb

# 2. Launch the clean React + FastAPI web demo (http://127.0.0.1:8000)
python api.py
```

## Key Files
- [Cold_Chain_Spoilage_Project.ipynb](Cold_Chain_Spoilage_Project.ipynb) — Clean 4-step notebook for your viva walkthrough
- [VIVA_PREP.md](VIVA_PREP.md) — 5-minute viva study sheet
- [src/pipeline.py](src/pipeline.py) — Modular Python pipeline
- [api.py](api.py) & [frontend/](frontend/) — Minimal web predictor UI
