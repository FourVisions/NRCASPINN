# NRCASPINNs: Nonlinear Residual-Connected Adaptive Sampling Physics-Informed Neural Networks

Research code for the paper:

> **Zhenbang Wei, Hongli An.** *Nonlinear residual-connected adaptive sampling physics-informed neural networks for high-order rogue waves of the Kuralay-II equation.* **Communications in Theoretical Physics**, 2026, 78: 115004.  
> DOI: [10.1088/1572-9494/ae9c1b](https://doi.org/10.1088/1572-9494/ae9c1b)

This repository contains the research code used to train and evaluate **NRCASPINNs** for high-order rogue waves of the coupled complex **Kuralay-II** equation, including forward prediction and data-driven inverse parameter discovery.

## Method overview

Standard PINNs struggle with high-order rogue waves because:

1. **Sampling**: random collocation points rarely cover the narrow, steep peak region;
2. **Network expressiveness**: plain feed-forward / additive residual networks struggle to represent the large dynamic range of rogue waves.

NRCASPINNs addresses both issues:

- **Adaptive sampling**: points in large-gradient regions are added to the loss together with initial/boundary points (`Loss_IBG`);
- **Nonlinear residual connections**: the residual block uses a multiplicative gain modulation `x ⊙ F(x) + x` instead of the usual additive `x + F(x)`;
- **Complex-valued Kuralay-II equation**: `q = a + ib` is split into real and imaginary parts, and the residuals `f_Re`, `f_Im`, `g` are included in the loss.

## Key results (from the paper)

| Setting | Result |
|---|---|
| Kuralay-II, 1st-order rogue wave | Relative L2 error reduced from `10^-1` to `10^-3`; iterations `5821 → 657` |
| Kuralay-II, 2nd-order rogue wave | Relative L2 error reduced from `10^-1` to `10^-3`; iterations `2137 → 851` |
| Inverse problem with 5% Gaussian noise | Two-parameter identification error still below `0.5%` |
| Baseline comparison | Plain PINN fails to capture high-order peak structures; NRCASPINNs recovers them |

### Example figures

| 1st-order: NRCASPINNs | 1st-order: baseline |
|---|---|
| ![first NRC](figures/first_nrc.png) | ![first ASPINN](figures/first_aspinn.png) |

| 2nd-order: NRCASPINNs | 2nd-order: baseline |
|---|---|
| ![second NRC](figures/second_nrc.png) | ![second ASPINN](figures/second_aspinn.png) |

## Repository structure

```text
.
├── pinns_ssh/                  # Main NRCASPINNs experiments (Kuralay-II, CHKP, etc.)
│   ├── K2/                     # Kuralay-II: first/second order, forward and inverse
│   │   ├── new1/               # 1st-order NRCASPINN / baseline experiments
│   │   ├── new2/               # 2nd-order NRCASPINN / baseline experiments
│   │   ├── first_inverse_one/  # 1st-order single-parameter inversion
│   │   ├── first_inverse_two/  # 1st-order two-parameter inversion
│   │   ├── second_inverse/     # 2nd-order inversion
│   │   └── ...
│   ├── 参数识别0/2/5/           # Parameter discovery under 0% / 2% / 5% noise
│   ├── chkp_3_rogue/           # CHKP 3rd-order rogue wave baseline experiments
│   ├── chkp_inverse/           # CHKP inverse experiments
│   ├── draw_fig/code/          # Plotting scripts for paper figures
│   ├── draw_time/              # Time-evolution plotting scripts
│   └── 相对L2误差/              # Relative L2 error scripts
├── PythonProject/              # PINN baseline implementations and utilities
├── pinns_tutorial/             # Exploratory / tutorial implementations
├── PythonProject1/             # Small experiment script
├── figures/                    # Four selected result figures
├── requirements.txt
└── README.md
```

## Important notes about the code

This is **research code**, not a polished software package:

- Several scripts contain the author's original absolute paths (for example `/home/anhl002/...` or local Windows paths) for `.mat` data files. Please update `data_q`, `data_v`, and output paths before running.
- Experiments were run with **Python 3.10 + PyTorch 2.5** (with CUDA where available). A few exploratory scripts also import TensorFlow.
- The original workspace was about **3.1 GB** and included datasets (`.mat`), trained checkpoints (`.pth`), generated figures (`.png` / `.eps`), Maple worksheets (`.mw`), and third-party PyTorch learning materials. To keep the repository lightweight and within GitHub limits, **data, checkpoints, generated figures, Maple worksheets, and third-party learning materials are not included**.
- Some experiment folders contain near-duplicate scripts from different runs (e.g. parameter-noise experiments); they are kept for traceability of the reported experiments.
- No production data or credentials are included.

## Getting started

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Then open a script such as `pinns_ssh/K2/new1/first_pinn.py` (baseline) or `pinns_ssh/K2/new1/first_nrc.py` (NRCASPINNs) and update the data paths at the top of the file. The `.mat` files needed by the scripts can be regenerated from the analytic solutions / symbolic scripts or requested from the authors.

## Citation

If you use this code, please cite:

```bibtex
@article{Wei2026NRCASPINNs,
  author  = {Wei, Zhenbang and An, Hongli},
  title   = {Nonlinear residual-connected adaptive sampling physics-informed neural networks for high-order rogue waves of the Kuralay-II equation},
  journal = {Communications in Theoretical Physics},
  year    = {2026},
  volume  = {78},
  pages   = {115004},
  doi     = {10.1088/1572-9494/ae9c1b}
}
```

## Contact

- Zhenbang Wei — Nanjing University of Science and Technology, School of Mathematics and Statistics
- GitHub: [FourVisions](https://github.com/FourVisions)
