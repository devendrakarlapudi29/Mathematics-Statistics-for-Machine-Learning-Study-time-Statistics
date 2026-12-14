"""
Walkthrough Reproduction (Separate Folder)
Reproduces baseline descriptive statistics and gradient descent using the
paired 8-value study-hours and quiz-marks dataset.
"""

from pathlib import Path
import sys

# Allow importing shared functions from parent week-02 folder
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from study_time_stats import (
    compute_dot_product,
    compute_mean,
    compute_median,
    compute_pearson_correlation,
    compute_std,
    compute_variance,
    gradient_descent_linear,
)


def main():
    study_hours = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
    quiz_marks = [42, 48, 55, 62, 68, 74, 81, 88]

    print("=== Walkthrough Reproduction ===")
    print(f"Study Hours: {study_hours}")
    print(f"Quiz Marks : {quiz_marks}")
    print(f"Mean (hours)          : {compute_mean(study_hours):.4f}")
    print(f"Median (hours)        : {compute_median(study_hours):.4f}")
    print(f"Pop Variance (ddof=0) : {compute_variance(study_hours, ddof=0):.4f}")
    print(f"Samp Variance (ddof=1): {compute_variance(study_hours, ddof=1):.4f}")
    print(f"Samp Std Dev (ddof=1) : {compute_std(study_hours, ddof=1):.4f}")
    print(f"Dot Product           : {compute_dot_product(study_hours, quiz_marks):.4f}")
    r, status = compute_pearson_correlation(study_hours, quiz_marks)
    print(f"Correlation r         : {r:.4f} ({status})")

    w, b, losses = gradient_descent_linear(study_hours, quiz_marks, lr=0.01, iterations=100)
    print(f"GD (lr=0.01, 100 it)  : w={w:.4f}, b={b:.4f}, final_MSE={losses[-1]:.4f}")


if __name__ == "__main__":
    main()
