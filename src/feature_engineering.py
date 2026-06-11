"""
Derive new features from existing columns and visualize their relationship with survival.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


OUTPUTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")
os.makedirs(OUTPUTS_DIR, exist_ok=True)


def extract_title(df: pd.DataFrame) -> pd.DataFrame:
    """Extract title from the Name column.

    Maps rare titles to 'Rare' and standardizes common ones.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned Titanic dataframe (must have 'Name' column).

    Returns
    -------
    pd.DataFrame
        Dataframe with a new 'Title' column.
    """
    df = df.copy()
    df["Title"] = df["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False)

    # Standardize titles
    title_map = {
        "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs",
        "Lady": "Rare", "Countess": "Rare", "Dona": "Rare",
        "Dr": "Rare", "Rev": "Rare", "Sir": "Rare",
        "Jonkheer": "Rare", "Don": "Rare", "Major": "Rare",
        "Col": "Rare", "Capt": "Rare",
    }
    df["Title"] = df["Title"].replace(title_map)

    print("=" * 60)
    print("6.1  TITLE EXTRACTION")
    print("=" * 60)
    print(df["Title"].value_counts().to_string())

    return df


def create_family_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create FamilySize and IsAlone features.

    - FamilySize = SibSp + Parch + 1
    - IsAlone = 1 if FamilySize == 1, else 0

    Parameters
    ----------
    df : pd.DataFrame
        Titanic dataframe.

    Returns
    -------
    pd.DataFrame
        Dataframe with new family features.
    """
    df = df.copy()
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    print("\n" + "=" * 60)
    print("6.2  FAMILY FEATURES")
    print("=" * 60)
    print(f"  FamilySize range: {df['FamilySize'].min()} - {df['FamilySize'].max()}")
    print(f"  Alone passengers: {df['IsAlone'].sum()} ({df['IsAlone'].mean() * 100:.1f}%)")
    print(f"\n  FamilySize distribution:")
    print(df["FamilySize"].value_counts().sort_index().to_string())

    return df


def bin_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create binned versions of Age and Fare.

    Parameters
    ----------
    df : pd.DataFrame
        Titanic dataframe.

    Returns
    -------
    pd.DataFrame
        Dataframe with AgeBin and FareBin columns.
    """
    df = df.copy()

    # Age bins
    df["AgeBin"] = pd.cut(df["Age"],
                          bins=[0, 12, 18, 35, 60, 100],
                          labels=["Child", "Teen", "Young Adult", "Adult", "Senior"])

    # Fare bins
    df["FareBin"] = pd.qcut(df["Fare"], q=4,
                            labels=["Low", "Medium", "High", "Very High"])

    print("\n" + "=" * 60)
    print("6.3  BINNED FEATURES")
    print("=" * 60)
    print("\n  AgeBin distribution:")
    print(df["AgeBin"].value_counts().sort_index().to_string())
    print("\n  FareBin distribution:")
    print(df["FareBin"].value_counts().to_string())

    return df


def plot_engineered_features(df: pd.DataFrame) -> None:
    """Visualize survival rates for all engineered features.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with engineered features (Title, FamilySize, IsAlone,
        AgeBin, FareBin).
    """
    eng_cols = ["Title", "FamilySize", "IsAlone", "AgeBin", "FareBin"]
    available = [c for c in eng_cols if c in df.columns]

    n_cols = 3
    n_rows = (len(available) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7 * n_cols, 6 * n_rows))
    fig.suptitle("Engineered Features vs Survival",
                 fontsize=18, fontweight="bold", y=1.02)

    if n_rows == 1:
        axes = [axes]
    axes_flat = [ax for row in axes for ax in (row if hasattr(row, '__iter__') else [row])]

    for idx, col in enumerate(available):
        ax = axes_flat[idx]

        # Survival rate per group
        surv = df.groupby(col)["Survived"].apply(
            lambda x: x.astype(int).mean() * 100
        ).reset_index()
        surv.columns = [col, "Survival Rate (%)"]

        sns.barplot(x=col, y="Survival Rate (%)", data=surv, ax=ax,
                    hue=col, palette="RdYlGn", edgecolor="black",
                    linewidth=0.8, legend=False)
        ax.set_title(f"Survival by {col}", fontsize=14, fontweight="bold")
        ax.set_xlabel(col, fontsize=12)
        ax.set_ylabel("Survival Rate (%)", fontsize=12)
        ax.set_ylim(0, 105)

        # Value labels
        for bar in ax.patches:
            height = bar.get_height()
            if height > 0:
                ax.text(bar.get_x() + bar.get_width() / 2., height + 1,
                        f"{height:.1f}%", ha="center", fontsize=10, fontweight="bold")

        # Rotate x labels if needed
        if col in ["Title", "AgeBin", "FareBin"]:
            ax.tick_params(axis="x", rotation=30)

    # Hide unused axes
    for idx in range(len(available), len(axes_flat)):
        axes_flat[idx].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "engineered_features.png"), dpi=150, bbox_inches="tight")
    plt.show()
