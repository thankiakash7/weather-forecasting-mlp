# 7-Day Weather Forecasting with a Multilayer Perceptron

MSc Machine Learning assignment (934G5) — University of Sussex, 2026.

## What this project does

Builds and trains a multilayer perceptron in PyTorch to forecast four weather variables seven days ahead, for any location on Earth. The model is trained on the ML 2026A2 Hurricane dataset, compiled from NASA GLDAS and MERRA-2 reanalysis products (January 2023 – August 2025).

**Target variables (7-day forecast):**
- Rain rate (Rainf_tavg)
- Wind speed (Wind_f_inst)
- Surface pressure (Psurf_f_inst)
- Wind direction (Wind_dir_p1000)

**Input features:**
- Historical values of all four target variables
- Shortwave and longwave downward radiation (SWdown_f_tavg, LWdown_f_tavg)
- Temporal features (day of year, location coordinates)

## Approach

| Step | Description |
|------|-------------|
| Data loading | Six variable subfolders of NetCDF/CSV files merged by location and date |
| Feature engineering | 7-day lag features; target is the value 7 days after the last observation |
| Train/val/test split | Temporal split — test set is July–August 2025 |
| Normalisation | StandardScaler fitted on training data only |
| Model | MLP with configurable hidden layers, ReLU activations, dropout |
| Training | Adam optimiser, MSE loss, early stopping on validation loss |
| Evaluation | Per-variable MAE and RMSE on held-out test set |

Wind direction is treated carefully — it wraps at 360 degrees, so predictions are clipped back into the valid compass range.

## Results

Test outputs are in `test_outputs.csv`. The model was evaluated on July–August 2025 across sampled global locations.

## How to run

```bash
pip install torch pandas numpy scikit-learn matplotlib
```

Open `weather_forecasting_mlp.ipynb` in Jupyter or Google Colab. Set `DATA_ROOT` in the Configuration cell to your local dataset folder, then run all cells.

```python
# Configuration cell — only line that needs changing:
MANUAL_DATA_ROOT = Path("/path/to/ML_2026A2_Hurricane_dataset")
```

The notebook detects the available hardware automatically and runs on CUDA, Apple Silicon (MPS), or CPU.

## Tech stack

- Python 3.x
- PyTorch
- Pandas, NumPy
- Scikit-learn (StandardScaler)
- Matplotlib

## Dataset

NASA GLDAS (Global Land Data Assimilation System) and MERRA-2 reanalysis data, compiled as the ML 2026A2 Hurricane dataset for the University of Sussex ML module. Not included in this repository due to size — contact the module team for access.

---

*Part of my MSc Data Science portfolio. See more at [github.com/thankiakash7](https://github.com/thankiakash7)*
