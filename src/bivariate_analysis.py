"""
Explore relationships between individual features and the target variable (Survived).
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


OUTPUTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")
os.makedirs(OUTPUTS_DIR, exist_ok=True)


def survival_by_category(df: pd.DataFrame) -> None:
    """Plot survival rates across categorical features.

    Shows grouped bar charts for Sex, Pclass, and Embarked vs Survived.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned Titanic dataframe.
    """
    cat_cols = ["Sex", "Pclass", "Embarked"]
    available = [c for c in cat_cols if c in df.columns]

    fig, axes = plt.subplots(1, len(available), figsize=(6 * len(available), 6))
    fig.suptitle("Survival Rate by Categorical Features",
                 fontsize=18, fontweight="bold", y=1.02)

    if len(available) == 1:
        axes = [axes]

    for idx, col in enumerate(available):
        ax = axes[idx]

        # Calculate survival rate
        surv_rate = df.groupby(col)["Survived"].apply(
            lambda x: (x.astype(int).mean() * 100)
        ).reset_index()
        surv_rate.columns = [col, "Survival Rate (%)"]

        # Grouped count plot
        sns.countplot(x=col, hue="Survived", data=df, ax=ax,
                      palette=["#e74c3c", "#2ecc71"], edgecolor="black", linewidth=0.8)
        ax.set_title(f"Survival by {col}", fontsize=14, fontweight="bold")
        ax.set_xlabel(col, fontsize=12)
        ax.set_ylabel("Count", fontsize=12)
        ax.legend(title="Survived", labels=["No", "Yes"], fontsize=10)

        # Add survival rate annotation
        for i, row in surv_rate.iterrows():
            ax.text(i, ax.get_ylim()[1] * 0.95,
                    f"{row['Survival Rate (%)']:.1f}%",
                    ha="center", fontsize=11, fontweight="bold", color="#2c3e50",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "survival_by_category.png"), dpi=150, bbox_inches="tight")
    plt.show()


def survival_by_numerical(df: pd.DataFrame) -> None:
    """Plot numerical feature distributions split by survival status.

    Shows overlapping KDE plots for Age and violin/box plots for Fare.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned Titanic dataframe.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Numerical Features vs Survival",
                 fontsize=18, fontweight="bold", y=1.02)

    # --- Age KDE by Survived ---
    ax = axes[0][0]
    for survived, color, label in [(0, "#e74c3c", "Did Not Survive"),
                                    (1, "#2ecc71", "Survived")]:
        subset = df[df["Survived"].astype(int) == survived]["Age"].dropna()
        sns.kdeplot(subset, ax=ax, color=color, label=label,
                    fill=True, alpha=0.3, linewidth=2)
    ax.set_title("Age Distribution by Survival", fontsize=14, fontweight="bold")
    ax.set_xlabel("Age", fontsize=12)
    ax.legend(fontsize=10)

    # --- Fare KDE by Survived ---
    ax = axes[0][1]
    for survived, color, label in [(0, "#e74c3c", "Did Not Survive"),
                                    (1, "#2ecc71", "Survived")]:
        subset = df[df["Survived"].astype(int) == survived]["Fare"].dropna()
        sns.kdeplot(subset, ax=ax, color=color, label=label,
                    fill=True, alpha=0.3, linewidth=2)
    ax.set_title("Fare Distribution by Survival", fontsize=14, fontweight="bold")
    ax.set_xlabel("Fare", fontsize=12)
    ax.legend(fontsize=10)

    # --- Age violin plot ---
    ax = axes[1][0]
    sns.violinplot(x="Survived", y="Age", data=df, ax=ax,
                   palette=["#e74c3c", "#2ecc71"], inner="quartile")
    ax.set_title("Age Violin Plot by Survival", fontsize=14, fontweight="bold")
    ax.set_xticklabels(["Did Not Survive", "Survived"])

    # --- Fare box plot ---
    ax = axes[1][1]
    sns.boxplot(x="Survived", y="Fare", data=df, ax=ax,
                palette=["#e74c3c", "#2ecc71"], width=0.5)
    ax.set_title("Fare Box Plot by Survival", fontsize=14, fontweight="bold")
    ax.set_xticklabels(["Did Not Survive", "Survived"])

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "survival_by_numerical.png"), dpi=150, bbox_inches="tight")
    plt.show()


def cross_tabulations(df: pd.DataFrame) -> None:
    """Print cross-tabulation tables for key feature combinations.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned Titanic dataframe.
    """
    print("=" * 60)
    print("4.3  CROSS-TABULATION TABLES")
    print("=" * 60)

    combos = [
        ("Sex", "Survived"),
        ("Pclass", "Survived"),
        ("Embarked", "Survived"),
        ("Pclass", "Sex"),
    ]

    for col1, col2 in combos:
        if col1 in df.columns and col2 in df.columns:
            print(f"\n--- {col1} x {col2} ---")
            ct = pd.crosstab(df[col1], df[col2], margins=True)
            print(ct.to_string())

            # Percentage version
            ct_pct = pd.crosstab(df[col1], df[col2], normalize="index") * 100
            print(f"\n    (Row %):")
            print(ct_pct.round(1).to_string())
            print()
