"""
Week 02 Practical Assignment: Mathematics & Statistics for Machine Learning
Topic: Study-time Statistics, Vector Operations, Outlier/Constant Tests, and Gradient Descent
"""

import math
import matplotlib.pyplot as plt


def compute_mean(values):
    if not values:
        raise ValueError("Input list cannot be empty.")
    return sum(values) / len(values)


def compute_median(values):
    if not values:
        raise ValueError("Input list cannot be empty.")
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    mid = n // 2
    if n % 2 == 1:
        return float(sorted_vals[mid])
    return (sorted_vals[mid - 1] + sorted_vals[mid]) / 2.0


def compute_variance(values, ddof=0):
    """
    Compute variance with explicit degrees-of-freedom convention:
      - ddof=0: Population variance (divides by N)
      - ddof=1: Sample variance (divides by N - 1)
    """
    n = len(values)
    if n - ddof <= 0:
        raise ValueError("Degrees of freedom (N - ddof) must be positive.")
    mean_val = compute_mean(values)
    sq_diffs = [(x - mean_val) ** 2 for x in values]
    return sum(sq_diffs) / (n - ddof)


def compute_std(values, ddof=0):
    return math.sqrt(compute_variance(values, ddof=ddof))


def compute_dot_product(vec_a, vec_b):
    if len(vec_a) != len(vec_b):
        raise ValueError("Vectors must have the same length for dot product.")
    return sum(a * b for a, b in zip(vec_a, vec_b))


def compute_pearson_correlation(vec_x, vec_y):
    """
    Compute Pearson correlation coefficient r.
    Handles zero standard deviation (constant vector) cleanly without ZeroDivisionError.
    Note: Correlation measures linear association only and does NOT imply causation.
    """
    if len(vec_x) != len(vec_y):
        raise ValueError("Vectors must have the same length.")
    n = len(vec_x)
    mean_x = compute_mean(vec_x)
    mean_y = compute_mean(vec_y)

    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(vec_x, vec_y))
    denom_x = math.sqrt(sum((x - mean_x) ** 2 for x in vec_x))
    denom_y = math.sqrt(sum((y - mean_y) ** 2 for y in vec_y))
    denom = denom_x * denom_y

    if denom == 0.0:
        return None, "Undefined (division by zero: at least one vector has zero standard deviation)."
    return num / denom, "OK"


def gradient_descent_linear(x_vals, y_vals, lr=0.01, iterations=100):
    """
    Fit y_hat = w * x + b using Mean Squared Error (MSE) loss:
      L(w, b) = (1 / N) * sum((w * x_i + b - y_i)^2)
    """
    n = len(x_vals)
    w = 0.0
    b = 0.0
    losses = []

    for _ in range(iterations):
        preds = [w * x + b for x in x_vals]
        errors = [pred - y for pred, y in zip(preds, y_vals)]
        mse = sum(e ** 2 for e in errors) / n
        losses.append(mse)

        # Clip or stop cleanly if numerical overflow occurs at high learning rates
        if not math.isfinite(mse) or mse > 1e12:
            break

        dw = (2.0 / n) * sum(e * x for e, x in zip(errors, x_vals))
        db = (2.0 / n) * sum(errors)

        w -= lr * dw
        b -= lr * db

    return w, b, losses


def print_stats_block(label, values):
    mean_v = compute_mean(values)
    median_v = compute_median(values)
    pop_var = compute_variance(values, ddof=0)
    samp_var = compute_variance(values, ddof=1)
    pop_std = compute_std(values, ddof=0)
    samp_std = compute_std(values, ddof=1)

    print(f"--- {label} ---")
    print(f"Values             : {values}")
    print(f"Mean               : {mean_v:.4f}")
    print(f"Median             : {median_v:.4f}")
    print(f"Population Var (N) : {pop_var:.4f}")
    print(f"Sample Var (N-1)   : {samp_var:.4f}")
    print(f"Population Std (N) : {pop_std:.4f}")
    print(f"Sample Std (N-1)   : {samp_std:.4f}")
    print()
    return {
        "mean": mean_v,
        "median": median_v,
        "pop_var": pop_var,
        "samp_var": samp_var,
        "pop_std": pop_std,
        "samp_std": samp_std,
    }


def main():
    # 1. Paired 8-day dataset (self-created synthetic sample)
    study_hours = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
    quiz_marks = [42, 48, 55, 62, 68, 74, 81, 88]

    print("=" * 64)
    print("WEEK 02 PRACTICAL: STUDY-TIME STATISTICS & GRADIENT DESCENT")
    print("=" * 64)
    print("Variance Convention: Population uses N (ddof=0); Sample uses N-1 (ddof=1).\n")

    # 2. Descriptive statistics
    base_stats = print_stats_block("Baseline Daily Study Hours (N=8)", study_hours)
    print_stats_block("Paired Quiz Marks (N=8)", quiz_marks)

    # 3. Dot product & Correlation
    small_a = [2.0, 3.0, 4.0]
    small_b = [5.0, 1.0, 2.0]
    small_dot = compute_dot_product(small_a, small_b)
    paired_dot = compute_dot_product(study_hours, quiz_marks)
    corr_r, corr_status = compute_pearson_correlation(study_hours, quiz_marks)

    print("--- Vector Operations & Correlation ---")
    print(f"Small vector dot product {small_a} . {small_b} = {small_dot:.4f}")
    print(f"Paired dot product (study_hours . quiz_marks)    = {paired_dot:.4f}")
    print(f"Pearson correlation r (study_hours, quiz_marks)  = {corr_r:.4f} ({corr_status})")
    print("Note: Strong positive correlation indicates linear association, NOT causation.\n")

    # 4. Outlier Test (5.0 -> 25.0)
    study_hours_outlier = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 25.0]
    outlier_stats = print_stats_block("Outlier Test (5.0 -> 25.0)", study_hours_outlier)

    print("--- Outlier Interpretation ---")
    print(
        f"Mean jumped from {base_stats['mean']:.4f} to {outlier_stats['mean']:.4f} "
        f"(+{outlier_stats['mean'] - base_stats['mean']:.4f}),"
    )
    print(
        f"Sample variance jumped from {base_stats['samp_var']:.4f} to "
        f"{outlier_stats['samp_var']:.4f},"
    )
    print(
        f"while Median stayed completely unchanged at {outlier_stats['median']:.4f}.\n"
    )

    # 5. Constant Vector Test ([5, 5, 5, 5, 5, 5, 5, 5])
    constant_vec = [5, 5, 5, 5, 5, 5, 5, 5]
    print_stats_block("Constant Vector Test", constant_vec)
    const_r, const_status = compute_pearson_correlation(constant_vec, quiz_marks)
    print("--- Constant Vector Division-by-Zero Check ---")
    print(f"Correlation result: {const_r} | Status: {const_status}\n")

    # 6. Gradient Descent Comparison (lr = 0.01 vs lr = 0.1)
    iterations = 100
    w_001, b_001, losses_001 = gradient_descent_linear(
        study_hours, quiz_marks, lr=0.01, iterations=iterations
    )
    w_01, b_01, losses_01 = gradient_descent_linear(
        study_hours, quiz_marks, lr=0.1, iterations=iterations
    )

    print("--- Gradient Descent Comparison (MSE Loss, 100 Iterations) ---")
    print(
        f"lr = 0.01 -> steps={len(losses_001)}, initial_loss={losses_001[0]:.4f}, "
        f"final_loss={losses_001[-1]:.4f}, w={w_001:.4f}, b={b_001:.4f}"
    )
    print(
        f"lr = 0.1  -> steps={len(losses_01)}, initial_loss={losses_01[0]:.4f}, "
        f"last_recorded_loss={losses_01[-1]:.4f} (diverged/overflowed if steps < {iterations})"
    )

    # 7. Plot Loss vs Iteration
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].plot(range(1, len(losses_001) + 1), losses_001, color="#1d4ed8", linewidth=2)
    axes[0].set_title("Gradient Descent (lr = 0.01): Converges Smoothly")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("MSE Loss")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].plot(
        range(1, len(losses_01) + 1),
        losses_01,
        color="#dc2626",
        marker="o",
        markersize=4,
        linewidth=2,
    )
    axes[1].set_yscale("log")
    axes[1].set_title("Gradient Descent (lr = 0.1): Diverges (Log Scale)")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("MSE Loss (log scale)")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.suptitle("Study-Time Linear Regression: Loss vs. Iteration", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("loss_vs_iteration.png", dpi=150)
    plt.close()
    print("\nSaved plot: loss_vs_iteration.png")


if __name__ == "__main__":
    main()
