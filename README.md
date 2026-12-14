# AeroTwin

2D Physics-Informed Neural Network (PINN) prototype for High-Pressure Turbine (HPT) flow geometry using **DeepXDE** (PyTorch backend).

## Summary of Progress

### 14-12-2026

- **DeepXDE Setup (`src/verify_deepxde.py`)**: Installed `deepxde==1.15.1` with PyTorch (`2.6.0+cpu` on CPU) and verified PDE autograd + training with a 20-line 1D Poisson sanity check.
- **2D Domain Locked (`src/geometry_domain.py`)**: Selected the 2D meridional `(x, r)` passage from `data/processed/hub_geometry.csv` (1,000 pts) and `data/processed/shroud_geometry.csv` (100 pts), separating the boundary into **hub**, **shroud**, **inlet**, and **outlet** edges and building a `deepxde.geometry.Polygon`.
- **Coordinate Normalization (`CoordinateScaler`)**: Scaled `(x, r)` into `[0, 1]^2` and saved physical min/max bounds (`x: [247.00003, 258.0]`, `r: [12.053736, 15.715928]`) to `data/processed/meridional_domain_bounds.json` for converting predictions back to physical units (`0.000e+00` round-trip error).
- **Checkpoint Plot (`src/visualization.py`)**: Generated `data/processed/normalized_meridional_domain.png` showing the normalized `[0, 1]^2` fluid domain with clearly separated hub, shroud, inlet, and outlet edges.

## Quick Commands

```powershell
# 1. Verify DeepXDE + PyTorch backend
python src/verify_deepxde.py

# 2. Normalize domain, save bounds, and generate checkpoint plot
$env:DDE_BACKEND="pytorch"
python -m src.geometry_domain
```

## Key Files

- `src/data_inspection.py`, `src/data_preprocessing.py` — CFD file discovery and geometry CSV cleaning
- `src/verify_deepxde.py` — 20-line DeepXDE sanity check
- `src/geometry_domain.py` — Meridional domain loader, `[0, 1]^2` `CoordinateScaler`, and DeepXDE polygon builder
- `src/visualization.py` — Blade and normalized domain plotting helpers
- `data/processed/meridional_domain_bounds.json` — Saved physical coordinate bounds
- `data/processed/normalized_meridional_domain.png` — Normalized domain checkpoint plot
