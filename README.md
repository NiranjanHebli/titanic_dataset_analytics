![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-150458?style=flat-square&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.7%2B-11557C?style=flat-square&logo=plotly&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-0.13%2B-4C72B0?style=flat-square)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat-square&logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen?style=flat-square)

# Titanic Dataset -- End-to-End Exploratory Data Analysis

## Overview

This project provides a **modular, production-quality Exploratory Data Analysis (EDA)** pipeline for the classic [Kaggle Titanic dataset](https://www.kaggle.com/c/titanic/data). The analysis investigates survival patterns among the 891 passengers aboard the RMS Titanic, uncovering how factors like gender, socio-economic class, age, family size, and embarkation port influenced survival outcomes.

The codebase follows a clean **separation of concerns** design: all analysis logic lives in reusable Python modules under `src/`, while a master Jupyter notebook in `notebooks/` orchestrates the full pipeline step by step. Raw data and generated outputs are kept in their own dedicated directories, making the project easy to navigate, extend, and reproduce.

### Key Highlights

- **7-step modular pipeline** covering the full EDA lifecycle -- from data loading through feature engineering to a final summary report.
- **16 reusable functions** across 7 Python modules, each with type hints, docstrings, and parameter documentation.
- **10 publication-quality visualizations** automatically saved to the `outputs/` directory, including heatmaps, KDE plots, violin plots, pair plots, and grouped bar charts.
- **Comprehensive summary report** printed at the end with key statistics, survival predictors ranked by correlation, and notable patterns discovered in the data.
- **Clean project structure** with separate directories for raw data, notebooks, source modules, and auto-generated outputs.


## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/NiranjanHebli/titanic_dataset_analytics.git

cd titanic-dataset-eda

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch Jupyter and run the notebook
jupyter lab notebooks/eda.ipynb
```

Run all cells in the notebook sequentially. Each cell imports functions from the corresponding `src/` module and executes one step of the analysis. All plots are displayed inline and also saved to the `outputs/` directory.

## EDA Pipeline

The analysis is organized into 7 sequential steps. Each step corresponds to a dedicated Python module under `src/` with well-defined, reusable functions:

| Step | Module | Description | Key Functions |
|------|--------|-------------|---------------|
| 1 | `data_loader.py` | Load the CSV and display shape, dtypes, descriptive statistics, info, and memory usage | `load_data()`, `initial_inspection()` |
| 2 | `data_cleaning.py` | Visualize missing values (heatmap + bar chart), impute Age (median by Pclass) and Embarked (mode), drop Cabin, remove duplicates, cast categorical types | `show_missing()`, `clean_data()`, `cast_types()` |
| 3 | `univariate_analysis.py` | Plot histograms with KDE for numerical features, count plots for categorical features, and box plots for outlier detection using the IQR method | `plot_numerical_distributions()`, `plot_categorical_distributions()`, `plot_outliers()` |
| 4 | `bivariate_analysis.py` | Analyse survival rates across Sex, Pclass, and Embarked with grouped bar charts; show Age and Fare distributions by survival with KDE, violin, and box plots; print cross-tabulation tables | `survival_by_category()`, `survival_by_numerical()`, `cross_tabulations()` |
| 5 | `multivariate_analysis.py` | Generate a lower-triangle correlation heatmap, a scatter-matrix pair plot colored by survival, and a Pclass x Sex interaction analysis with heatmap and grouped bars | `correlation_heatmap()`, `pair_plot()`, `grouped_survival()` |
| 6 | `feature_engineering.py` | Extract Title from Name (Mr, Mrs, Miss, Master, Rare), create FamilySize and IsAlone flags, bin Age into life stages and Fare into quartiles, and visualize all engineered features vs. survival | `extract_title()`, `create_family_features()`, `bin_features()`, `plot_engineered_features()` |
| 7 | `summary_report.py` | Print a comprehensive textual report with dataset overview, survival statistics, key findings by feature, top predictors ranked by correlation, and notable patterns | `generate_summary()` |

## Generated Outputs

All visualizations are saved as high-resolution PNG images (150 DPI) in the `outputs/` directory:

| File | Description |
|------|-------------|
| `missing_values.png` | Heatmap and bar chart showing missing data distribution |
| `numerical_distributions.png` | Histograms with KDE overlay for Age, Fare, SibSp, Parch |
| `categorical_distributions.png` | Count plots with percentages for Survived, Pclass, Sex, Embarked |
| `outlier_boxplots.png` | Box plots with Q1/Q3/median annotations for outlier detection |
| `survival_by_category.png` | Grouped bar charts showing survival rate by Sex, Pclass, Embarked |
| `survival_by_numerical.png` | KDE, violin, and box plots for Age and Fare split by survival |
| `correlation_heatmap.png` | Lower-triangle correlation matrix with annotated coefficients |
| `pair_plot.png` | Scatter-matrix pair plot colored by survival status |
| `grouped_survival.png` | Pclass x Sex interaction shown as heatmap and grouped bar chart |
| `engineered_features.png` | Survival rates for Title, FamilySize, IsAlone, AgeBin, FareBin |

## Dataset

**Source**: [Kaggle Titanic -- Machine Learning from Disaster](https://www.kaggle.com/c/titanic/data)

The dataset contains records for 891 passengers from the RMS Titanic. Each row represents one passenger with the following attributes:

| Column | Type | Description |
|--------|------|-------------|
| PassengerId | int | Unique identifier for each passenger |
| Survived | int | Survival indicator (0 = No, 1 = Yes) |
| Pclass | int | Ticket class as a proxy for socio-economic status (1 = Upper, 2 = Middle, 3 = Lower) |
| Name | str | Full name including title (e.g., Mr., Mrs., Miss.) |
| Sex | str | Gender of the passenger |
| Age | float | Age in years; fractional if under 1, estimated ages are in xx.5 format |
| SibSp | int | Number of siblings or spouses aboard |
| Parch | int | Number of parents or children aboard |
| Ticket | str | Ticket number |
| Fare | float | Passenger fare in British pounds |
| Cabin | str | Cabin number (sparse -- 77% missing) |
| Embarked | str | Port of embarkation (C = Cherbourg, Q = Queenstown, S = Southampton) |

### Variable Notes

- **Pclass** serves as a proxy for socio-economic status. 1st class passengers had the highest survival rates.
- **SibSp** includes siblings (brother, sister, stepbrother, stepsister) and spouses (husband, wife).
- **Parch** includes parents (mother, father) and children (daughter, son, stepdaughter, stepson). Some children traveled with a nanny only, so parch=0.
- **Age** is estimated for some passengers and appears as xx.5. Children under 1 have fractional ages.

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| pandas | >= 2.0 | Data manipulation and analysis |
| numpy | >= 1.24 | Numerical computing |
| matplotlib | >= 3.7 | Base plotting library |
| seaborn | >= 0.13 | Statistical data visualization |
| jupyterlab | >= 4.0 | Interactive notebook environment |

