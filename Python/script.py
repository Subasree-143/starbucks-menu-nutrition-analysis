import pandas as pd
import numpy as np
import seaborn as sns
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import SelectFromModel, VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

#1.Load the dataset
# Input directory
input_path = Path("C:/Users/subas/OneDrive/Desktop/starbucks data-science/data/raw")
# Output directory
output_path = Path("C:/Users/subas/OneDrive/Desktop/starbucks data-science/data/processed")
output_path.mkdir(parents=True, exist_ok=True)

# Define input files
file1 = input_path / "starbucks_drinkMenu_expanded.csv"
file2 = input_path / "starbucks-menu-nutrition-drinks.csv"
file3 = input_path / "starbucks-menu-nutrition-food.csv"

# Read dataset
df1 = pd.read_csv(file1)
df2 = pd.read_csv(file2)
df3 = pd.read_csv(file3, encoding="utf-16")

# Save processed datasets
df1.to_csv(output_path / "starbucks_drinkMenu_cleaned.csv", index=False)
df2.to_csv(output_path / "starbucks-menu-nutrition-drinks_cleaned.csv", index=False)
df3.to_csv(output_path / "starbucks-menu-nutrition-food_cleaned.csv", index=False)

print("All three datasets saved successfully!")

#df.head : Look at first 5 rows
print("starbucks_drinkMenu_cleaned head:\n",df1.head())
print("starbucks-menu-nutrition-drinks_cleaned head:\n",df2.head())
print("starbucks-menu-nutrition-food_cleaned head:\n",df3.head())

#df.info : Return quick summary of the dataset
print("starbucks_drinkMenu_cleaned info:\n",df1.info)
print("starbucks-menu-nutrition-drinks_cleaned info:\n",df2.info)
print("starbucks-menu-nutrition-food_cleaned info:\n",df3.info)

#df.describe : Gives you the statistical information about numeric columns
print("starbucks_drinkMenu_cleaned describe:\n",df1.describe())
print("starbucks-menu-nutrition-drinks_cleaned describe:\n",df2.describe())
print("starbucks-menu-nutrition-food_cleaned describe:\n",df3.describe())

#df.shape : Tells you total number of rows and columns
print("starbucks_drinkMenu_cleaned shape:\n",df1.shape)
print("starbucks-menu-nutrition-drinks_cleaned shape:\n",df2.shape)
print("starbucks-menu-nutrition-food_cleaned shape:\n",df3.shape)

#2.Data Preprocessing
def preprocess_starbucks_df(
    df: pd.DataFrame,
    target_col: str | None = None,
    task: str = "regression",
    iqr_multiplier: float = 1.5,
    max_missing_frac: float = 0.60,
    corr_threshold: float = 0.90,
) -> tuple[pd.DataFrame, ColumnTransformer | None, list[str]]:
    data = df.copy()
    data.columns = [str(c).strip() for c in data.columns]

    #  Duplicate removal
    data = data.drop_duplicates().reset_index(drop=True)

    #  Datatype conversion
    data = data.replace(
        to_replace=["", "-", "–", "—", "NA", "N/A", "na", "n/a", "null", "NULL", "None", "?"],
        value=np.nan,
    )

    for col in data.columns:
        if col == target_col:
            continue
        if pd.api.types.is_numeric_dtype(data[col]):
            data[col] = pd.to_numeric(data[col], errors="coerce")
        elif data[col].dtype == object or pd.api.types.is_string_dtype(data[col]):
            stripped = (
                data[col]
                .astype(str)
                .str.strip()
                .str.replace(r"(mg|kcal|g|%|[,$€£\s])", "", regex=True)
            )
            converted = pd.to_numeric(stripped, errors="coerce")
            non_null_orig = data[col].notna().sum()
            non_null_conv = converted.notna().sum()
            if non_null_orig > 0 and (non_null_conv / non_null_orig) >= 0.70:
                data[col] = converted

    feature_cols = [c for c in data.columns if c != target_col]
    num_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(data[c])]
    cat_cols = [c for c in feature_cols if c not in num_cols]

    for c in cat_cols:
        data[c] = data[c].where(data[c].isna(), data[c].astype(str).str.strip())

    #  Handling missing values
    if feature_cols:
        missing_frac = data[feature_cols].isna().mean()
        cols_to_drop = missing_frac[missing_frac > max_missing_frac].index.tolist()
        if cols_to_drop:
            data = data.drop(columns=cols_to_drop)
            num_cols = [c for c in num_cols if c not in cols_to_drop]
            cat_cols = [c for c in cat_cols if c not in cols_to_drop]

    if target_col and target_col in data.columns:
        data = data.dropna(subset=[target_col]).reset_index(drop=True)

    data = data.dropna(how="all").reset_index(drop=True)

    # Outlier handling
    for col in num_cols:
        q1 = data[col].quantile(0.25)
        q3 = data[col].quantile(0.75)
        iqr = q3 - q1
        if pd.notna(iqr) and iqr > 0:
            low = q1 - iqr_multiplier * iqr
            high = q3 + iqr_multiplier * iqr
            data[col] = data[col].clip(lower=low, upper=high)

    #  Data encoding + Data normalization
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    transformers = []
    if num_cols:
        transformers.append(("num", num_pipe, num_cols))
    if cat_cols:
        transformers.append(("cat", cat_pipe, cat_cols))

    if not transformers:
        return data, None, []

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    X_raw = data.drop(columns=[target_col]) if (target_col and target_col in data.columns) else data
    X_encoded_scaled = preprocessor.fit_transform(X_raw)
    encoded_names = preprocessor.get_feature_names_out().tolist()

    #  Feature selection
    var_sel = VarianceThreshold(threshold=0.01)
    X_var = var_sel.fit_transform(X_encoded_scaled)
    var_names = [f for f, keep in zip(encoded_names, var_sel.get_support()) if keep]

    if not var_names:
        return pd.DataFrame(columns=[target_col] if target_col else []), preprocessor, []

    if target_col and target_col in data.columns:
        y = data[target_col].to_numpy()
        model = (
            RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            if task == "classification"
            else RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        )
        sfm = SelectFromModel(estimator=model, threshold="median")
        X_sel = sfm.fit_transform(X_var, y)
        selected_features = [f for f, keep in zip(var_names, sfm.get_support()) if keep]
    else:
        corr = pd.DataFrame(X_var, columns=var_names).corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        high_corr_drop = [c for c in upper.columns if (upper[c] > corr_threshold).any()]
        selected_features = [f for f in var_names if f not in high_corr_drop]
        keep_idx = [var_names.index(f) for f in selected_features]
        X_sel = X_var[:, keep_idx]

    cleaned_df = pd.DataFrame(X_sel, columns=selected_features)
    if target_col and target_col in data.columns:
        cleaned_df[target_col] = data[target_col].reset_index(drop=True)

    return cleaned_df, preprocessor, selected_features


df1_clean, _, _ = preprocess_starbucks_df(df1)
df2_clean, _, _ = preprocess_starbucks_df(df2)
df3_clean, _, _ = preprocess_starbucks_df(df3)

df1_clean.to_csv(output_path / "starbucks_drinkMenu_cleaned.csv", index=False)
df2_clean.to_csv(output_path / "starbucks-menu-nutrition-drinks_cleaned.csv", index=False)
df3_clean.to_csv(output_path / "starbucks-menu-nutrition-food_cleaned.csv", index=False)

print("Saved files to:", output_path.resolve())