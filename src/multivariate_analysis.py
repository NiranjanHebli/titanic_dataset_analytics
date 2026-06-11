"""
Explore correlations and interactions between multiple features simultaneously.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


OUTPUTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")
os.makedirs(OUTPUTS_DIR, exist_ok=True)


def correlation_heatmap(df: pd.DataFrame) -> None:
    """Plot a correlation heatmap for all numerical features.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned Titanic dataframe.
    """
    # Select only numeric columns
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()

    # Create mask for upper triangle
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(12, 9))

    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    sns.heatmap(corr, mask=mask, cmap=cmap, vmin=-1, vmax=1, center=0,
                annot=True, fmt=".2f", square=True, linewidths=1,
                cbar_kws={"shrink": 0.8}, ax=ax)

    ax.set_title("Correlation Heatmap (Numerical Features)",
                 fontsize=18, fontweight="bold", pad=20)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "correlation_heatmap.png"), dpi=150, bbox_inches="tight")
    plt.show()

    # Print strongest correlations
    print("=" * 60)
    print("5.1  STRONGEST CORRELATIONS WITH Survived")
    print("=" * 60)
    if "Survived" in corr.columns:
        surv_corr = corr["Survived"].drop("Survived").abs().sort_values(ascending=False)
        for feat, val in surv_corr.items():
            direction = "+" if corr.loc[feat, "Survived"] > 0 else "-"
            bar = "#" * int(val * 20)
            print(f"  {feat:15s} {direction}{val:.3f}  {bar}")


def pair_plot(df: pd.DataFrame) -> None:
    """Create a pair plot of key numerical features colored by Survived.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned Titanic dataframe.
    """
    cols = ["Survived", "Age", "Fare", "Pclass", "SibSp", "Parch"]
    available = [c for c in cols if c in df.columns]

    plot_df = df[available].copy()
    plot_df["Survived"] = plot_df["Survived"].astype(int)

    g = sns.pairplot(plot_df, hue="Survived",
                     palette={0: "#e74c3c", 1: "#2ecc71"},
                     diag_kind="kde", plot_kws={"alpha": 0.5, "s": 20},
                     height=2.2, aspect=1.2)
    g.figure.suptitle("Pair Plot (colored by Survival)", fontsize=16,
                      fontweight="bold", y=1.02)

    plt.savefig(os.path.join(OUTPUTS_DIR, "pair_plot.png"), dpi=150, bbox_inches="tight")
    plt.show()


def grouped_survival(df: pd.DataFrame) -> None:
    """Analyse survival rate by Pclass x Sex interaction.

    Produces a heatmap-style visualization and a grouped bar chart.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned Titanic dataframe.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Survival Rate: Pclass x Sex Interaction",
                 fontsize=18, fontweight="bold", y=1.02)

    # --- Pivot table heatmap ---
    ax = axes[0]
    pivot = df.pivot_table(values="Survived", index="Pclass", columns="Sex",
                           aggfunc=lambda x: x.astype(int).mean() * 100)

    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="RdYlGn", ax=ax,
                linewidths=2, vmin=0, vmax=100,
                cbar_kws={"label": "Survival Rate (%)"})
    ax.set_title("Survival Rate Heatmap", fontsize=14, fontweight="bold")
    ax.set_ylabel("Pclass", fontsize=12)
    ax.set_xlabel("Sex", fontsize=12)

    # --- Grouped bar chart ---
    ax = axes[1]
    surv_grouped = df.groupby(["Pclass", "Sex"])["Survived"].apply(
        lambda x: x.astype(int).mean() * 100
    ).reset_index()
    surv_grouped.columns = ["Pclass", "Sex", "Survival Rate (%)"]

    sns.barplot(x="Pclass", y="Survival Rate (%)", hue="Sex",
                data=surv_grouped, ax=ax,
                palette=["#3498db", "#e74c3c"], edgecolor="black", linewidth=0.8)
    ax.set_title("Survival Rate by Pclass & Sex", fontsize=14, fontweight="bold")
    ax.set_xlabel("Pclass", fontsize=12)
    ax.set_ylabel("Survival Rate (%)", fontsize=12)
    ax.legend(title="Sex", fontsize=10)
    ax.set_ylim(0, 105)

    # Add value labels
    for bar in ax.patches:
        height = bar.get_height()
        if height > 0:
            ax.text(bar.get_x() + bar.get_width() / 2., height + 1,
                    f"{height:.1f}%", ha="center", fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "grouped_survival.png"), dpi=150, bbox_inches="tight")
    plt.show()
