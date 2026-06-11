"""
Analyse individual feature distributions using histograms, KDE, count plots, and box plots.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


OUTPUTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")
os.makedirs(OUTPUTS_DIR, exist_ok=True)


def plot_numerical_distributions(df: pd.DataFrame) -> None:
    """Plot histograms with KDE overlay for numerical features.

    Features: Age, Fare, SibSp, Parch.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned Titanic dataframe.
    """
    numerical_cols = ["Age", "Fare", "SibSp", "Parch"]
    available = [c for c in numerical_cols if c in df.columns]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Numerical Feature Distributions", fontsize=18, fontweight="bold", y=1.02)

    palette = ["#3498db", "#e74c3c", "#2ecc71", "#9b59b6"]

    for idx, col in enumerate(available):
        ax = axes[idx // 2][idx % 2]
        sns.histplot(df[col], kde=True, ax=ax, color=palette[idx],
                     edgecolor="white", linewidth=0.5, alpha=0.7)
        ax.set_title(f"Distribution of {col}", fontsize=14, fontweight="bold")
        ax.set_xlabel(col, fontsize=12)
        ax.set_ylabel("Frequency", fontsize=12)

        # Add summary stats
        mean_val = df[col].mean()
        median_val = df[col].median()
        ax.axvline(mean_val, color="red", linestyle="--", linewidth=1.5, label=f"Mean: {mean_val:.2f}")
        ax.axvline(median_val, color="green", linestyle="-.", linewidth=1.5, label=f"Median: {median_val:.2f}")
        ax.legend(fontsize=9)

    # Hide unused axes
    for idx in range(len(available), 4):
        axes[idx // 2][idx % 2].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "numerical_distributions.png"), dpi=150, bbox_inches="tight")
    plt.show()


def plot_categorical_distributions(df: pd.DataFrame) -> None:
    """Plot count plots for categorical features.

    Features: Survived, Pclass, Sex, Embarked.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned Titanic dataframe.
    """
    cat_cols = ["Survived", "Pclass", "Sex", "Embarked"]
    available = [c for c in cat_cols if c in df.columns]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Categorical Feature Distributions", fontsize=18, fontweight="bold", y=1.02)

    palettes = ["#e74c3c,#2ecc71", "#3498db,#e67e22,#9b59b6",
                "#1abc9c,#e74c3c", "#f39c12,#8e44ad,#2980b9"]

    for idx, col in enumerate(available):
        ax = axes[idx // 2][idx % 2]
        counts = df[col].value_counts()
        colors = palettes[idx].split(",")[:len(counts)]

        sns.countplot(x=col, data=df, ax=ax, palette=colors,
                      edgecolor="black", linewidth=0.8, order=counts.index)
        ax.set_title(f"Distribution of {col}", fontsize=14, fontweight="bold")
        ax.set_xlabel(col, fontsize=12)
        ax.set_ylabel("Count", fontsize=12)

        # Add value labels on bars
        total = len(df)
        for bar in ax.patches:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height + total * 0.01,
                    f"{int(height)}\n({height / total * 100:.1f}%)",
                    ha="center", va="bottom", fontsize=10, fontweight="bold")

    for idx in range(len(available), 4):
        axes[idx // 2][idx % 2].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "categorical_distributions.png"), dpi=150, bbox_inches="tight")
    plt.show()


def plot_outliers(df: pd.DataFrame) -> None:
    """Plot box plots to detect outliers in numerical features.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned Titanic dataframe.
    """
    numerical_cols = ["Age", "Fare", "SibSp", "Parch"]
    available = [c for c in numerical_cols if c in df.columns]

    fig, axes = plt.subplots(1, len(available), figsize=(4 * len(available), 6))
    fig.suptitle("Outlier Detection -- Box Plots", fontsize=18, fontweight="bold", y=1.02)

    palette = ["#3498db", "#e74c3c", "#2ecc71", "#9b59b6"]

    if len(available) == 1:
        axes = [axes]

    for idx, col in enumerate(available):
        ax = axes[idx]
        sns.boxplot(y=df[col], ax=ax, color=palette[idx], width=0.4,
                    flierprops=dict(marker="o", markerfacecolor="red", markersize=5))
        ax.set_title(f"{col}", fontsize=14, fontweight="bold")
        ax.set_ylabel(col, fontsize=12)

        # Annotate quartiles
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        ax.text(0.55, q1, f"Q1: {q1:.1f}", transform=ax.get_yaxis_transform(),
                fontsize=9, color="gray")
        ax.text(0.55, q3, f"Q3: {q3:.1f}", transform=ax.get_yaxis_transform(),
                fontsize=9, color="gray")
        ax.text(0.55, df[col].median(), f"Med: {df[col].median():.1f}",
                transform=ax.get_yaxis_transform(), fontsize=9, color="blue")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "outlier_boxplots.png"), dpi=150, bbox_inches="tight")
    plt.show()

    # Print outlier counts
    print("=" * 60)
    print("3.3  OUTLIER SUMMARY (IQR Method)")
    print("=" * 60)
    for col in available:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = df[(df[col] < lower) | (df[col] > upper)]
        print(f"  {col:8s}: {len(outliers):3d} outliers  "
              f"(range: [{lower:.2f}, {upper:.2f}])")
