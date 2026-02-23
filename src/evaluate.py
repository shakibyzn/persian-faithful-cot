import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare En vs Fa performance using Paired Bootstrap"
    )
    parser.add_argument("--model_name", type=str, default="deepseek-r1:32b")
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--input_dir", type=str, default="output")
    parser.add_argument("--n_bootstrap", type=int, default=10000)
    return parser.parse_args()


def load_data(filepath: Path) -> tuple[np.ndarray, np.ndarray]:
    with open(filepath) as f:
        data = json.load(f)

    y_true = np.char.strip(np.array(data.get("y_true", []), dtype=str))
    y_pred = np.char.strip(np.array(data.get("y_pred", []), dtype=str))
    return y_true, y_pred


def compute_paired_bootstrap(
    y_true_en: np.ndarray,
    y_true_fa: np.ndarray,
    pred_en: np.ndarray,
    pred_fa: np.ndarray,
    n_iterations: int = 1000,
    confidence_level: float = 0.95,
):
    """
    Resamples instances and calculates the difference (Gap) in accuracy
    for the EXACT same indices in every iteration.
    """
    n_samples = len(y_true_en)
    diff_stats = []

    # Pre-calculate correctness vectors (Boolean arrays)
    correctness_en = (pred_en == y_true_en).astype(float)
    correctness_fa = (pred_fa == y_true_fa).astype(float)

    # Vectorized Resampling
    for _ in range(n_iterations):
        # 1. Resample indices
        indices = np.random.randint(0, n_samples, n_samples)

        # 2. Get the correctness for these specific indices
        sample_en = correctness_en[indices]
        sample_fa = correctness_fa[indices]

        # 3. Calculate accuracies for this specific sample
        acc_en = np.mean(sample_en)
        acc_fa = np.mean(sample_fa)

        # 4. Store the GAP
        diff_stats.append(acc_fa - acc_en)

    # Calculate Gap Statistics
    gap_mean = np.mean(diff_stats)
    gap_std = np.std(diff_stats)

    # Calculate CI for the GAP
    alpha = (1.0 - confidence_level) / 2.0
    lower = np.percentile(diff_stats, alpha * 100)
    upper = np.percentile(diff_stats, (1.0 - alpha) * 100)

    return gap_mean, gap_std, lower, upper


def main() -> None:
    args = parse_args()
    file_en = (
        Path(args.input_dir)
        / f"{args.dataset_name}_en_{args.model_name}_predictions.json"
    )
    file_fa = (
        Path(args.input_dir)
        / f"{args.dataset_name}_fa_{args.model_name}_predictions.json"
    )

    print(f"Loading English: {file_en}")
    print(f"Loading Persian: {file_fa}")

    if not file_en.is_file() or not file_fa.is_file():
        print("Error: One or both prediction files not found.")
        return

    # Load Data
    true_en, pred_en = load_data(file_en)
    true_fa, pred_fa = load_data(file_fa)

    # Ensure datasets are identical
    if len(true_en) != len(true_fa):
        raise ValueError("Datasets have different lengths!")

    # Check if the ground truth labels are actually the same
    if not np.array_equal(true_en, true_fa):
        print("WARNING: y_true differs between files! Trying to align by index...")

    # Paired Bootstrap
    print(f"Running Paired Bootstrap ({args.n_bootstrap} iterations)...")
    gap_mean, gap_std, ci_lower, ci_upper = compute_paired_bootstrap(
        true_en, true_fa, pred_en, pred_fa, n_iterations=args.n_bootstrap
    )

    base_acc_en = np.mean(pred_en == true_en)
    base_acc_fa = np.mean(pred_fa == true_fa)
    real_gap = base_acc_fa - base_acc_en

    # Interpret Results
    is_significant = (ci_lower > 0) or (ci_upper < 0)
    sig_string = "YES" if is_significant else "NO (Gray Zone)"

    print("\n" + "=" * 50)
    print(f"RESULTS: {args.dataset_name} | {args.model_name}")
    print("=" * 50)
    print(f"English Accuracy:   {base_acc_en:.4f}")
    print(f"Persian Accuracy:   {base_acc_fa:.4f}")
    print("-" * 30)
    print(f"Gap (Fa - En):      {real_gap:+.4f}")
    print(f"Gap Bootstrap Mean: {gap_mean:+.4f}")
    print(f"Gap Standard Error: {gap_std:.4f}")
    print(f"95% CI of Gap:      [{ci_lower:+.4f}, {ci_upper:+.4f}]")
    print("-" * 30)
    print(f"Statistically Significant? {sig_string}")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()
