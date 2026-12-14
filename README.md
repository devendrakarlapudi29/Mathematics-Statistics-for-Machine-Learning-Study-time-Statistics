# Week 02 — Practical Assignment: Study-Time Statistics & Gradient Descent

## Overview
This folder contains the complete implementation for **Week 02: Mathematics & Statistics for Machine Learning (Study-time Statistics)**, including:
- Descriptive statistics (mean, median, population & sample variance, population & sample standard deviation)
- Vector dot product and Pearson correlation
- Outlier sensitivity test (`5.0 -> 25.0`) and constant-vector (`[5, 5, 5, 5, 5, 5, 5, 5]`) division-by-zero handling
- Gradient descent MSE loss comparison across learning rates `0.01` and `0.1`
- A separate `walkthrough/` subfolder reproducing the baseline walkthrough calculations

## Folder Structure
```text
week-02/
├── README.md
├── requirements.txt
├── study_time_stats.py
├── calculation_steps.md
├── sample_output.txt
├── loss_vs_iteration.png
└── walkthrough/
    ├── walkthrough_reproduction.py
    └── walkthrough_output.txt
```

## Data Provenance
- **Source**: Self-created synthetic 8-day paired dataset (`study_hours` and `quiz_marks`), adapted from the assignment's paired example (`study_hours = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]`, `quiz_marks = [42, 48, 55, 62, 68, 74, 81, 88]`). No external data file is required.

## Dependencies & Execution Instructions
- **Python**: Python 3.8+
- **Dependencies**: `matplotlib` (listed in `requirements.txt`; all statistical and gradient descent calculations use the Python standard library `math`).

Install dependencies and run from inside `week-02/`:
```bash
pip install -r requirements.txt
python3 study_time_stats.py
```

To run the walkthrough reproduction separately:
```bash
python3 walkthrough/walkthrough_reproduction.py
```

## Variance Convention
Both conventions are explicitly computed and labeled in `study_time_stats.py`:
- **Population variance ($\sigma^2$, `ddof=0`)**: Divides the sum of squared deviations by $N = 8$.
- **Sample variance ($s^2$, `ddof=1`)**: Divides the sum of squared deviations by $N - 1 = 7$ (Bessel's correction).

## Key Observations
1. **Correlation vs. Causation**: `study_hours` and `quiz_marks` have a strong positive Pearson correlation ($r = 0.9950$), which indicates a strong linear association in this paired sample—not a causal proof that extra hours alone cause higher marks.
2. **Outlier Sensitivity (`5.0 -> 25.0`)**: Replacing a single value (`5.0` with `25.0`) caused the mean to jump from `2.8125` to `5.3125` and the sample variance to surge from `1.7812` to `64.2812`, while the median remained unchanged at `2.7500`, demonstrating why the median is robust to extreme outliers.
3. **Constant Vector Division-by-Zero**: For `[5, 5, 5, 5, 5, 5, 5, 5]`, both variance and standard deviation are `0.0`. `compute_pearson_correlation()` checks for a zero denominator and returns `(None, "Undefined...")` instead of raising a `ZeroDivisionError`.
4. **Learning Rate Stability (`0.01` vs. `0.1`)**: On unscaled `study_hours` (`1.0` to `5.0`), `lr = 0.01` converges smoothly from MSE `4417.7500` to `59.7711` over 100 iterations, whereas `lr = 0.1` overshoots the minimum and diverges exponentially (reaching `8.54e8` by iteration 100), as shown in `loss_vs_iteration.png`.
