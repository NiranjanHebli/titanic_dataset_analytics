"""
Identify missing values, handle duplicates, impute gaps, and fix data types.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


OUTPUTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")
os.makedirs(OUTPUTS_DIR, exist_ok=True)


def show_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Visualize and summarize missing values.

    Creates a heatmap and a bar chart of missing data, and returns
    a summary table.

    Parameters
    ----------
    df : pd.DataFrame
        The raw Titanic dataframe.

    Returns
    -------
    pd.DataFrame
        Summary table with missing count and percentage per column.
    """
    # --- Summary table ---
    missing_count = df.isnull().sum()
    missing_pct = (missing_count / len(df)) * 100
    missing_summary = pd.DataFrame({
        "Missing Count": missing_count,
        "Missing %": missing_pct.round(2)
    })
    missing_summary = missing_summary[missing_summary["Missing Count"] > 0]
    missing_summary = missing_summary.sort_values("Missing Count", ascending=False)

    print("=" * 60)
    print("2.1  MISSING VALUES SUMMARY")
    print("=" * 60)
    if missing_summary.empty:
        print("No missing values found!")
    else:
        print(missing_summary.to_string())

    # --- Heatmap ---
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    sns.heatmap(df.isnull(), cbar=True, yticklabels=False,
                cmap="YlOrRd", ax=axes[0])
    axes[0].set_title("Missing Values Heatmap", fontsize=14, fontweight="bold")

    # --- Bar chart ---
    if not missing_summary.empty:
        colors = sns.color_palette("YlOrRd_r", len(missing_summary))
        missing_summary["Missing Count"].plot(
            kind="barh", ax=axes[1], color=colors, edgecolor="black"
        )
        axes[1].set_title("Missing Values by Column", fontsize=14, fontweight="bold")
        axes[1].set_xlabel("Count")
        for i, (count, pct) in enumerate(
            zip(missing_summary["Missing Count"], missing_summary["Missing %"])
        ):
            axes[1].text(count + 5, i, f"{count} ({pct}%)", va="center", fontsize=10)
    else:
        axes[1].text(0.5, 0.5, "No Missing Values", transform=axes[1].transAxes,
                     ha="center", va="center", fontsize=16)
        axes[1].set_axis_off()

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "missing_values.png"), dpi=150, bbox_inches="tight")
    plt.show()

    return missing_summary


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing values and remove duplicates.

    Strategy:
    - Age:     Median imputation grouped by Pclass.
    - Embarked: Fill with the mode (most frequent port).
    - Cabin:   Drop entirely (too many missing values).
    - Duplicates: Drop if any exist.

    Parameters
    ----------
    df : pd.DataFrame
        The raw Titanic dataframe.

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe.
    """
    df_clean = df.copy()

    print("=" * 60)
    print("2.2  DATA CLEANING")
    print("=" * 60)

    # --- Age: median by Pclass ---
    age_medians = df_clean.groupby("Pclass")["Age"].median()
    print(f"\n-> Imputing Age with median per Pclass:")
    for pclass, median_age in age_medians.items():
        mask = (df_clean["Age"].isnull()) & (df_clean["Pclass"] == pclass)
        count = mask.sum()
        df_clean.loc[mask, "Age"] = median_age
        print(f"  Pclass {pclass}: filled {count} values with median = {median_age}")

    # --- Embarked: mode ---
    embarked_mode = df_clean["Embarked"].mode()[0]
    embarked_missing = df_clean["Embarked"].isnull().sum()
    df_clean["Embarked"] = df_clean["Embarked"].fillna(embarked_mode)
    print(f"\n-> Embarked: filled {embarked_missing} missing values with mode = '{embarked_mode}'")

    # --- Cabin: drop ---
    if "Cabin" in df_clean.columns:
        cabin_missing = df_clean["Cabin"].isnull().sum()
        df_clean.drop(columns=["Cabin"], inplace=True)
        print(f"\n-> Cabin: dropped column ({cabin_missing} missing = "
              f"{cabin_missing / len(df) * 100:.1f}%)")

    # --- Duplicates ---
    dup_count = df_clean.duplicated().sum()
    if dup_count > 0:
        df_clean = df_clean.drop_duplicates()
        print(f"\n-> Removed {dup_count} duplicate rows")
    else:
        print(f"\n-> No duplicate rows found")

    # --- Final check ---
    remaining = df_clean.isnull().sum().sum()
    print(f"\n[OK] Cleaning complete. Remaining missing values: {remaining}")
    print(f"   Shape after cleaning: {df_clean.shape}")

    return df_clean


def cast_types(df: pd.DataFrame) -> pd.DataFrame:
    """Cast columns to appropriate data types.

    - Survived -> category (0/1)
    - Pclass   -> category (ordinal)
    - Sex      -> category
    - Embarked -> category

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned Titanic dataframe.

    Returns
    -------
    pd.DataFrame
        Dataframe with corrected dtypes.
    """
    df = df.copy()
    cat_cols = ["Survived", "Pclass", "Sex", "Embarked"]

    print("\n" + "=" * 60)
    print("2.3  TYPE CASTING")
    print("=" * 60)
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype("category")
            print(f"  {col:12s} -> category  (unique: {df[col].nunique()})")

    return df
