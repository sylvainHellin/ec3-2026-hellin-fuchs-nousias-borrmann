"""
BIM-QA Evaluation Analysis Script

Computes statistics and generates visualizations for the GNI 2026 paper:
"Systematic Evaluation of AI-Driven BIM Question Answering Systems"
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

# Configuration
FIGURES_DIR = Path(__file__).parent / "figures"
DATA_FILE = Path(__file__).parent.parent / "results.csv"

# Plotting style
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 150,
})


def load_and_preprocess_data(filepath: Path) -> pd.DataFrame:
    """Load CSV and convert criteria columns to numeric."""
    df = pd.read_csv(filepath, encoding="utf-8-sig")

    # Clean column names
    df.columns = df.columns.str.strip()

    # Rename for easier access
    column_mapping = {
        "binary accuracy": "binary_accuracy",
        "question_cat": "category",
        "crit 0: answer attempted": "attempted",
        "crit 1: faithfulness": "faithfulness",
        "crit 2: completeness": "completeness",
        "crit 3: transparency": "transparency",
        "crit 4: relevance": "relevance",
    }
    df = df.rename(columns=column_mapping)

    # Convert y/n/na to numeric (1/0/NaN)
    criteria_cols = ["attempted", "faithfulness", "completeness", "transparency", "relevance"]
    for col in criteria_cols:
        df[col] = df[col].str.strip().str.lower()
        df[col] = df[col].map({"y": 1, "n": 0, "na": np.nan})

    return df


def compute_basic_statistics(df: pd.DataFrame) -> dict:
    """Compute per-category and overall statistics."""
    stats_dict = {}

    # Overall statistics
    stats_dict["overall"] = {
        "n_questions": len(df),
        "binary_accuracy": df["binary_accuracy"].mean() * 100,
        "answer_attempted": df["attempted"].mean() * 100,
    }

    # Per-category statistics
    for cat in sorted(df["category"].unique()):
        cat_df = df[df["category"] == cat]
        attempted_df = cat_df[cat_df["attempted"] == 1]

        stats_dict[f"cat_{cat}"] = {
            "n_questions": len(cat_df),
            "binary_accuracy": cat_df["binary_accuracy"].mean() * 100,
            "answer_attempted": cat_df["attempted"].mean() * 100,
            "faithfulness": attempted_df["faithfulness"].mean() * 100 if len(attempted_df) > 0 else np.nan,
            "completeness": attempted_df["completeness"].mean() * 100 if len(attempted_df) > 0 else np.nan,
            "transparency": attempted_df["transparency"].mean() * 100 if len(attempted_df) > 0 else np.nan,
            "relevance": attempted_df["relevance"].mean() * 100 if len(attempted_df) > 0 else np.nan,
        }

    # Overall criteria (among attempted)
    attempted_df = df[df["attempted"] == 1]
    stats_dict["overall"]["faithfulness"] = attempted_df["faithfulness"].mean() * 100
    stats_dict["overall"]["completeness"] = attempted_df["completeness"].mean() * 100
    stats_dict["overall"]["transparency"] = attempted_df["transparency"].mean() * 100
    stats_dict["overall"]["relevance"] = attempted_df["relevance"].mean() * 100

    return stats_dict


def compute_phi_coefficient(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    """Compute phi coefficient and p-value for two binary variables."""
    # Remove NaN values
    mask = ~(x.isna() | y.isna())
    x_clean = x[mask].astype(int)
    y_clean = y[mask].astype(int)

    if len(x_clean) < 2:
        return np.nan, np.nan

    # Create contingency table
    contingency = pd.crosstab(x_clean, y_clean)

    # Ensure 2x2 table
    if contingency.shape != (2, 2):
        # Handle cases where one variable is constant
        return np.nan, np.nan

    # Chi-square test
    chi2, p_value, dof, expected = stats.chi2_contingency(contingency)

    # Phi coefficient
    n = contingency.sum().sum()
    phi = np.sqrt(chi2 / n)

    # Determine sign
    n11 = contingency.loc[1, 1] if 1 in contingency.index and 1 in contingency.columns else 0
    n00 = contingency.loc[0, 0] if 0 in contingency.index and 0 in contingency.columns else 0
    n10 = contingency.loc[1, 0] if 1 in contingency.index and 0 in contingency.columns else 0
    n01 = contingency.loc[0, 1] if 0 in contingency.index and 1 in contingency.columns else 0

    if (n11 * n00 - n10 * n01) < 0:
        phi = -phi

    return phi, p_value


def compute_correlation_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute phi coefficient matrix for binary variables."""
    # Only use attempted answers for criteria correlations
    attempted_df = df[df["attempted"] == 1].copy()

    # Exclude relevance as it has no variation (100% for all cases)
    variables = ["binary_accuracy", "faithfulness", "completeness", "transparency"]

    # Initialize matrices
    phi_matrix = pd.DataFrame(index=variables, columns=variables, dtype=float)
    pval_matrix = pd.DataFrame(index=variables, columns=variables, dtype=float)

    for var1 in variables:
        for var2 in variables:
            if var1 == var2:
                phi_matrix.loc[var1, var2] = 1.0
                pval_matrix.loc[var1, var2] = 0.0
            else:
                phi, pval = compute_phi_coefficient(attempted_df[var1], attempted_df[var2])
                phi_matrix.loc[var1, var2] = phi
                pval_matrix.loc[var1, var2] = pval

    return phi_matrix, pval_matrix


def compute_conditional_probabilities(df: pd.DataFrame) -> dict:
    """Compute conditional probabilities."""
    attempted_df = df[df["attempted"] == 1].copy()

    probs = {}

    # P(faithful | binary correct)
    binary_correct = attempted_df[attempted_df["binary_accuracy"] == 1]
    probs["P(faithful|binary_correct)"] = binary_correct["faithfulness"].mean() * 100

    # P(faithful | binary incorrect)
    binary_incorrect = attempted_df[attempted_df["binary_accuracy"] == 0]
    probs["P(faithful|binary_incorrect)"] = binary_incorrect["faithfulness"].mean() * 100

    # P(transparent | faithful)
    faithful = attempted_df[attempted_df["faithfulness"] == 1]
    probs["P(transparent|faithful)"] = faithful["transparency"].mean() * 100

    # P(transparent | unfaithful)
    unfaithful = attempted_df[attempted_df["faithfulness"] == 0]
    if len(unfaithful) > 0:
        probs["P(transparent|unfaithful)"] = unfaithful["transparency"].mean() * 100
    else:
        probs["P(transparent|unfaithful)"] = np.nan

    return probs


def compute_confusion_matrix(df: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """Compute confusion matrix: binary accuracy vs faithfulness."""
    attempted_df = df[df["attempted"] == 1].copy()

    # Remove rows with NaN faithfulness
    valid_df = attempted_df.dropna(subset=["faithfulness"])

    # Create confusion matrix
    # Rows: Binary accuracy (0, 1)
    # Cols: Faithfulness (0, 1)
    cm = pd.crosstab(
        valid_df["binary_accuracy"],
        valid_df["faithfulness"],
        rownames=["Binary Accuracy"],
        colnames=["Faithfulness"],
    )

    # Compute agreement metrics
    total = cm.sum().sum()
    agreement = (cm.loc[0, 0] if 0 in cm.index and 0 in cm.columns else 0) + (
        cm.loc[1, 1] if 1 in cm.index and 1 in cm.columns else 0
    )
    agreement_rate = agreement / total * 100

    # Cohen's kappa
    po = agreement / total
    pe = (
        (cm.loc[0, :].sum() if 0 in cm.index else 0)
        * (cm.loc[:, 0].sum() if 0 in cm.columns else 0)
        + (cm.loc[1, :].sum() if 1 in cm.index else 0) * (cm.loc[:, 1].sum() if 1 in cm.columns else 0)
    ) / (total**2)
    kappa = (po - pe) / (1 - pe) if pe != 1 else 0

    metrics = {
        "agreement_rate": agreement_rate,
        "cohens_kappa": kappa,
        "n_samples": total,
    }

    return cm.values, metrics


# =============================================================================
# Visualization Functions
# =============================================================================


def plot_category_heatmap(df: pd.DataFrame, save_path: Path) -> None:
    """Figure 1: Category performance heatmap."""
    # Compute per-category criteria rates
    categories = sorted(df["category"].unique())
    criteria = ["Faithfulness", "Completeness", "Transparency", "Relevance"]

    data = []
    for cat in categories:
        cat_df = df[(df["category"] == cat) & (df["attempted"] == 1)]
        row = [
            cat_df["faithfulness"].mean() * 100,
            cat_df["completeness"].mean() * 100,
            cat_df["transparency"].mean() * 100,
            cat_df["relevance"].mean() * 100,
        ]
        data.append(row)

    heatmap_data = pd.DataFrame(data, index=[f"Cat {c}" for c in categories], columns=criteria)

    fig, ax = plt.subplots(figsize=(7, 4))

    # Create heatmap with annotations using blue scale
    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt=".0f",
        cmap="Blues",  # Blue scale as requested
        vmin=0,
        vmax=100,
        cbar_kws={"label": "Pass Rate (%)"},
        ax=ax,
        linewidths=1.0,
        linecolor="white",
        annot_kws={"size": 10, "weight": "normal"},
    )

    ax.set_xlabel("")
    ax.set_ylabel("Question Category", fontweight="medium")
    ax.set_title("Evaluation Criteria Performance by Question Category", fontweight="medium", pad=15)

    plt.tight_layout()
    plt.savefig(save_path, format="png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_binary_vs_faithfulness(df: pd.DataFrame, save_path: Path) -> None:
    """Figure 2: Binary accuracy vs faithfulness comparison."""
    categories = sorted(df["category"].unique())

    binary_acc = []
    faithfulness = []

    for cat in categories:
        cat_df = df[df["category"] == cat]
        binary_acc.append(cat_df["binary_accuracy"].mean() * 100)

        attempted_df = cat_df[cat_df["attempted"] == 1]
        faithfulness.append(attempted_df["faithfulness"].mean() * 100)

    x = np.arange(len(categories))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 4.5))

    # Use blue scale (darker blue for binary, lighter blue for faithfulness)
    color_binary = "#08519c"  # Dark blue
    color_faith = "#6baed6"   # Light blue

    bars1 = ax.bar(
        x - width / 2,
        binary_acc,
        width,
        label="Binary Accuracy",
        color=color_binary,
        edgecolor="none",
        alpha=0.9,
    )
    bars2 = ax.bar(
        x + width / 2,
        faithfulness,
        width,
        label="Faithfulness",
        color=color_faith,
        edgecolor="none",
        alpha=0.9,
    )

    # Add subtle grid
    ax.yaxis.grid(True, linestyle="--", alpha=0.3, zorder=0)
    ax.set_axisbelow(True)

    ax.set_xlabel("Question Category", fontweight="medium")
    ax.set_ylabel("Rate (%)", fontweight="medium")
    ax.set_title("Binary Accuracy vs Faithfulness by Category", fontweight="medium", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Cat {c}" for c in categories])
    ax.legend(frameon=True, fancybox=False, edgecolor="gray", framealpha=0.9)
    ax.set_ylim(0, 105)

    # Add value labels on bars (simplified)
    for bar in bars1:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 1,
            f"{height:.0f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    for bar in bars2:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 1,
            f"{height:.0f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    # Remove top and right spines for cleaner look
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, format="png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_correlation_matrix(phi_matrix: pd.DataFrame, pval_matrix: pd.DataFrame, save_path: Path) -> None:
    """Figure 3: Correlation matrix heatmap."""
    fig, ax = plt.subplots(figsize=(6, 5))

    # Create mask for upper triangle
    mask = np.triu(np.ones_like(phi_matrix, dtype=bool), k=1)

    # Clean labels without line breaks for better readability (relevance excluded)
    labels = ["Binary Accuracy", "Faithfulness", "Completeness", "Transparency"]

    # Create annotated heatmap
    phi_values = phi_matrix.astype(float).values

    # Also mask any remaining NaN values
    mask = mask | np.isnan(phi_values)

    sns.heatmap(
        phi_values,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu",  # Blue for positive, red for negative (not reversed)
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=1.5,
        linecolor="white",
        cbar_kws={"label": "Phi Coefficient", "shrink": 0.75},
        ax=ax,
        xticklabels=labels,
        yticklabels=labels,
        annot_kws={"size": 10},
    )

    # Rotate x-axis labels for better readability
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)

    ax.set_title("Correlation Matrix (Phi Coefficient)", fontweight="medium", pad=15)

    plt.tight_layout()
    plt.savefig(save_path, format="png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def print_statistics_report(
    basic_stats: dict,
    phi_matrix: pd.DataFrame,
    pval_matrix: pd.DataFrame,
    cond_probs: dict,
    cm_metrics: dict,
) -> None:
    """Print comprehensive statistics report."""
    print("\n" + "=" * 70)
    print("BIM-QA EVALUATION ANALYSIS REPORT")
    print("=" * 70)

    print("\n--- BASIC STATISTICS ---")
    print(f"\nTotal questions: {basic_stats['overall']['n_questions']}")
    print(f"Overall binary accuracy: {basic_stats['overall']['binary_accuracy']:.1f}%")
    print(f"Overall answer attempted rate: {basic_stats['overall']['answer_attempted']:.1f}%")

    print("\n--- PER-CATEGORY STATISTICS ---")
    print(f"{'Category':<12} {'N':>4} {'Binary':>8} {'Attempted':>10} {'Faith':>8} {'Compl':>8} {'Transp':>8} {'Relev':>8}")
    print("-" * 70)

    for cat in [1, 2, 3, 4]:
        s = basic_stats[f"cat_{cat}"]
        print(
            f"Category {cat:<3} {s['n_questions']:>4} {s['binary_accuracy']:>7.1f}% {s['answer_attempted']:>9.1f}% "
            f"{s['faithfulness']:>7.1f}% {s['completeness']:>7.1f}% {s['transparency']:>7.1f}% {s['relevance']:>7.1f}%"
        )

    print("\n--- OVERALL CRITERIA (among attempted answers) ---")
    print(f"Faithfulness: {basic_stats['overall']['faithfulness']:.1f}%")
    print(f"Completeness: {basic_stats['overall']['completeness']:.1f}%")
    print(f"Transparency: {basic_stats['overall']['transparency']:.1f}%")
    print(f"Relevance: {basic_stats['overall']['relevance']:.1f}%")

    print("\n--- CORRELATION ANALYSIS (Phi Coefficients) ---")
    print("\nKey correlations:")
    print(f"  Binary Accuracy <-> Faithfulness: phi = {phi_matrix.loc['binary_accuracy', 'faithfulness']:.3f}")
    print(f"  Binary Accuracy <-> Transparency: phi = {phi_matrix.loc['binary_accuracy', 'transparency']:.3f}")
    print(f"  Faithfulness <-> Transparency:    phi = {phi_matrix.loc['faithfulness', 'transparency']:.3f}")
    print(f"  Faithfulness <-> Completeness:    phi = {phi_matrix.loc['faithfulness', 'completeness']:.3f}")

    print("\n--- CONDITIONAL PROBABILITIES ---")
    for key, value in cond_probs.items():
        print(f"  {key}: {value:.1f}%")

    print("\n--- CONFUSION MATRIX: Binary Accuracy vs Faithfulness ---")
    print(f"  Agreement rate: {cm_metrics['agreement_rate']:.1f}%")
    print(f"  Cohen's kappa: {cm_metrics['cohens_kappa']:.3f}")
    print(f"  N samples: {cm_metrics['n_samples']}")

    print("\n--- KEY INSIGHTS ---")
    ba_cat3 = basic_stats["cat_3"]["binary_accuracy"]
    faith_cat3 = basic_stats["cat_3"]["faithfulness"]
    print(f"1. Category 3 shows largest binary-faithfulness gap: {ba_cat3:.0f}% vs {faith_cat3:.0f}% ({ba_cat3 - faith_cat3:.0f} point difference)")
    print(f"2. Transparency uniformly poor: Cat1={basic_stats['cat_1']['transparency']:.0f}%, Cat2={basic_stats['cat_2']['transparency']:.0f}%, Cat3={basic_stats['cat_3']['transparency']:.0f}%, Cat4={basic_stats['cat_4']['transparency']:.0f}%")
    print(f"3. Category 4 abstention rate: {100 - basic_stats['cat_4']['answer_attempted']:.0f}%")
    print(f"4. Relevance at 100% provides no diagnostic value")

    print("\n" + "=" * 70)


def main():
    """Main analysis pipeline."""
    print("Loading data...")
    df = load_and_preprocess_data(DATA_FILE)
    print(f"Loaded {len(df)} question-answer pairs")

    print("\nComputing statistics...")
    basic_stats = compute_basic_statistics(df)
    phi_matrix, pval_matrix = compute_correlation_matrix(df)
    cond_probs = compute_conditional_probabilities(df)
    cm, cm_metrics = compute_confusion_matrix(df)

    print("\nGenerating figures...")
    plot_category_heatmap(df, FIGURES_DIR / "fig1_category_heatmap.png")
    plot_binary_vs_faithfulness(df, FIGURES_DIR / "fig2_binary_vs_faithfulness.png")
    plot_correlation_matrix(phi_matrix, pval_matrix, FIGURES_DIR / "fig3_correlation_matrix.png")

    print_statistics_report(basic_stats, phi_matrix, pval_matrix, cond_probs, cm_metrics)


if __name__ == "__main__":
    main()
