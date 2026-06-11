"""
Generate a comprehensive textual summary of EDA findings.
"""

import pandas as pd
import numpy as np


def generate_summary(df_raw: pd.DataFrame, df_clean: pd.DataFrame) -> None:
    """Print a comprehensive summary report of EDA findings.

    Parameters
    ----------
    df_raw : pd.DataFrame
        Original raw dataframe (before cleaning).
    df_clean : pd.DataFrame
        Cleaned & feature-engineered dataframe.
    """

    print("\n" + "=" * 60)
    print("  TITANIC EDA -- SUMMARY REPORT  ".center(60))
    print("=" * 60)

    # -- 1. Dataset Overview --
    print("\n[1] DATASET OVERVIEW")
    print("-" * 40)
    print(f"  Raw dataset shape  : {df_raw.shape[0]} rows x {df_raw.shape[1]} columns")
    print(f"  Clean dataset shape: {df_clean.shape[0]} rows x {df_clean.shape[1]} columns")
    cols_added = set(df_clean.columns) - set(df_raw.columns)
    cols_removed = set(df_raw.columns) - set(df_clean.columns)
    if cols_added:
        print(f"  Columns added      : {', '.join(sorted(cols_added))}")
    if cols_removed:
        print(f"  Columns removed    : {', '.join(sorted(cols_removed))}")

    # -- 2. Missing Values --
    print("\n[2] MISSING VALUES (Raw Data)")
    print("-" * 40)
    raw_missing = df_raw.isnull().sum()
    raw_missing = raw_missing[raw_missing > 0].sort_values(ascending=False)
    for col, count in raw_missing.items():
        pct = count / len(df_raw) * 100
        print(f"  {col:12s}: {count:4d} ({pct:5.1f}%)")
    clean_missing = df_clean.isnull().sum().sum()
    print(f"\n  After cleaning: {clean_missing} total missing values remaining")

    # -- 3. Survival Statistics --
    print("\n[3] SURVIVAL STATISTICS")
    print("-" * 40)
    survived = df_clean["Survived"].astype(int)
    total = len(survived)
    surv_count = survived.sum()
    died_count = total - surv_count
    print(f"  Total passengers : {total}")
    print(f"  Survived         : {surv_count} ({surv_count / total * 100:.1f}%)")
    print(f"  Did not survive  : {died_count} ({died_count / total * 100:.1f}%)")

    # -- 4. Key Findings --
    print("\n[4] KEY FINDINGS")
    print("-" * 40)

    # Sex
    male_surv = df_clean[df_clean["Sex"] == "male"]["Survived"].astype(int).mean() * 100
    female_surv = df_clean[df_clean["Sex"] == "female"]["Survived"].astype(int).mean() * 100
    print(f"\n  Gender:")
    print(f"     Female survival: {female_surv:.1f}%")
    print(f"     Male survival  : {male_surv:.1f}%")
    print(f"     -> Women were {female_surv / max(male_surv, 0.01):.1f}x more likely to survive")

    # Pclass
    print(f"\n  Ticket Class:")
    for pclass in sorted(df_clean["Pclass"].unique()):
        rate = df_clean[df_clean["Pclass"] == pclass]["Survived"].astype(int).mean() * 100
        print(f"     Class {pclass}: {rate:.1f}% survival")

    # Age
    print(f"\n  Age:")
    print(f"     Mean age: {df_clean['Age'].mean():.1f}")
    print(f"     Median age: {df_clean['Age'].median():.1f}")
    if "AgeBin" in df_clean.columns:
        for age_group in df_clean["AgeBin"].cat.categories:
            subset = df_clean[df_clean["AgeBin"] == age_group]
            if len(subset) > 0:
                rate = subset["Survived"].astype(int).mean() * 100
                print(f"     {age_group:12s}: {rate:.1f}% survival (n={len(subset)})")

    # Family
    if "IsAlone" in df_clean.columns:
        alone_surv = df_clean[df_clean["IsAlone"] == 1]["Survived"].astype(int).mean() * 100
        family_surv = df_clean[df_clean["IsAlone"] == 0]["Survived"].astype(int).mean() * 100
        print(f"\n  Family:")
        print(f"     Alone passengers survival  : {alone_surv:.1f}%")
        print(f"     With family survival       : {family_surv:.1f}%")

    # Embarked
    print(f"\n  Embarkation Port:")
    port_names = {"C": "Cherbourg", "Q": "Queenstown", "S": "Southampton"}
    for port in ["C", "Q", "S"]:
        subset = df_clean[df_clean["Embarked"] == port]
        if len(subset) > 0:
            rate = subset["Survived"].astype(int).mean() * 100
            print(f"     {port_names.get(port, port):12s} ({port}): "
                  f"{rate:.1f}% survival (n={len(subset)})")

    # Title
    if "Title" in df_clean.columns:
        print(f"\n  Title:")
        for title in df_clean["Title"].value_counts().index:
            subset = df_clean[df_clean["Title"] == title]
            rate = subset["Survived"].astype(int).mean() * 100
            print(f"     {title:8s}: {rate:.1f}% survival (n={len(subset)})")

    # -- 5. Top Predictors --
    print("\n[5] TOP SURVIVAL PREDICTORS (by correlation)")
    print("-" * 40)
    # Convert categorical Survived back to numeric for correlation
    corr_df = df_clean.copy()
    corr_df["Survived"] = corr_df["Survived"].astype(int)
    if "Pclass" in corr_df.columns:
        corr_df["Pclass"] = corr_df["Pclass"].astype(int)
    numeric_cols = corr_df.select_dtypes(include=[np.number]).columns
    if "Survived" in numeric_cols:
        corr_matrix = corr_df[numeric_cols].corr()
        corrs = corr_matrix["Survived"].drop("Survived").abs()
        corrs = corrs.sort_values(ascending=False)
        for feat, val in corrs.head(5).items():
            direction = "+" if corr_matrix.loc[feat, "Survived"] > 0 else "-"
            bar = "#" * int(val * 30)
            print(f"  {direction} {feat:15s} |{val:.3f}| {bar}")

    # -- 6. Notable Patterns --
    print("\n[6] NOTABLE PATTERNS")
    print("-" * 40)
    print("  * 'Women and children first' protocol is strongly evident in the data")
    print("  * Higher socio-economic status (1st class) correlates with higher survival")
    print(f"  * Passengers from Cherbourg had the highest survival rate")
    print("  * Solo travelers had lower survival rates than those with family")
    print("  * Fare is positively correlated with survival (higher fare -> better odds)")
    print("  * The 'Master' title (young boys) shows higher survival than adult males")

    print("\n" + "=" * 60)
    print("  END OF REPORT  ".center(60))
    print("=" * 60 + "\n")
