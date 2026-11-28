
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MinMaxScaler,
    OneHotEncoder,
    RobustScaler,
    StandardScaler,
)


def simulate_logistics_ingestion(n_rows: int = 50000, seed: int = 42) -> pd.DataFrame:
    """Simulates raw logistics telemetry extract with realistic operational defects."""
    rng = np.random.default_rng(seed)

    shipment_ids = [f"SHP-2026-{i:06d}" for i in range(1, n_rows + 1)]
    modes = rng.choice(
        ["Standard Class", "Second Class", "First Class", "Same Day"],
        size=n_rows,
        p=[0.50, 0.25, 0.18, 0.07],
    )
    hubs = rng.choice(["HUB_NORTH", "HUB_WEST", "HUB_SOUTH", "HUB_EAST"], size=n_rows)

    base_dates = pd.to_datetime("2026-01-01") + pd.to_timedelta(
        rng.integers(0, 365 * 24, size=n_rows), unit="h"
    )
    distance_km = np.round(rng.gamma(shape=2.5, scale=180.0, size=n_rows) + 15.0, 2)
    weight_kg = np.round(rng.lognormal(mean=1.8, sigma=0.75, size=n_rows), 2)

    sla_map = {
        "Same Day": 12.0,
        "First Class": 36.0,
        "Second Class": 72.0,
        "Standard Class": 120.0,
    }
    scheduled_hrs = np.array([sla_map[m] for m in modes])

    actual_hrs = np.round(
        scheduled_hrs * rng.normal(0.92, 0.22, size=n_rows) + (distance_km / 65.0), 2
    )
    actual_hrs = np.maximum(actual_hrs, 1.5)

    tier_mult = {
        "Same Day": 2.4,
        "First Class": 1.6,
        "Second Class": 1.2,
        "Standard Class": 1.0,
    }
    mult_arr = np.array([tier_mult[m] for m in modes])
    freight_cost = np.round((120.0 + 18.5 * weight_kg + 1.45 * distance_km) * mult_arr, 2)

    df = pd.DataFrame(
        {
            "shipment_id": shipment_ids,
            "order_timestamp": base_dates,
            "dispatch_timestamp": base_dates
            + pd.to_timedelta(rng.uniform(2, 18, n_rows), unit="h"),
            "shipping_mode": modes,
            "origin_hub": hubs,
            "distance_km": distance_km,
            "package_weight_kg": weight_kg,
            "freight_cost_inr": freight_cost,
            "actual_transit_hrs": actual_hrs,
            "scheduled_transit_hrs": scheduled_hrs,
        }
    )

    # 1. Missing values (MCAR & MAR patterns)
    df.loc[rng.choice(n_rows, int(0.06 * n_rows), replace=False), "freight_cost_inr"] = np.nan
    df.loc[rng.choice(n_rows, int(0.04 * n_rows), replace=False), "package_weight_kg"] = np.nan
    df.loc[rng.choice(n_rows, int(0.03 * n_rows), replace=False), "actual_transit_hrs"] = np.nan
    df.loc[rng.choice(n_rows, int(0.02 * n_rows), replace=False), "origin_hub"] = np.nan

    # 2. Categorical inconsistencies & whitespace
    typo_idx = rng.choice(n_rows, int(0.03 * n_rows), replace=False)
    df.loc[typo_idx, "shipping_mode"] = "first class "

    # 3. Unit-entry errors (grams entered instead of kg -> 1000x spike)
    spike_idx = rng.choice(n_rows, 45, replace=False)
    df.loc[spike_idx, "package_weight_kg"] *= 1000.0

    # 4. Physical impossibility (negative distances & reverse timestamps)
    neg_idx = rng.choice(n_rows, 30, replace=False)
    df.loc[neg_idx, "distance_km"] = -15.0
    rev_idx = rng.choice(n_rows, 25, replace=False)
    df.loc[rev_idx, "dispatch_timestamp"] = df.loc[
        rev_idx, "order_timestamp"
    ] - pd.Timedelta(hours=5)

    # 5. Duplicate EDI transmission rows
    dups = df.sample(n=250, random_state=seed)
    df = pd.concat([df, dups], ignore_index=True)

    return df


def audit_and_clean_structure(df: pd.DataFrame) -> pd.DataFrame:
    """Performs deduplication, string standardization, and domain validation."""
    clean_df = df.copy()

    initial_count = len(clean_df)
    clean_df = clean_df.drop_duplicates(subset=["shipment_id"], keep="first").reset_index(
        drop=True
    )
    print(f"Deduplication removed {initial_count - len(clean_df)} duplicate records.")

    clean_df["shipping_mode"] = (
        clean_df["shipping_mode"]
        .astype(str)
        .str.strip()
        .str.title()
        .replace({"1St Class": "First Class", "Nan": np.nan})
    )
    clean_df["origin_hub"] = clean_df["origin_hub"].str.strip().str.upper()

    invalid_time_mask = clean_df["dispatch_timestamp"] < clean_df["order_timestamp"]
    print(f"Flagged {invalid_time_mask.sum()} causal timestamp violations.")
    median_prep_time = (
        clean_df.loc[~invalid_time_mask, "dispatch_timestamp"]
        - clean_df.loc[~invalid_time_mask, "order_timestamp"]
    ).median()
    clean_df.loc[invalid_time_mask, "dispatch_timestamp"] = (
        clean_df.loc[invalid_time_mask, "order_timestamp"] + median_prep_time
    )

    clean_df.loc[clean_df["distance_km"] <= 0, "distance_km"] = np.nan
    clean_df.loc[clean_df["package_weight_kg"] <= 0, "package_weight_kg"] = np.nan

    return clean_df


def impute_missing_logistics_data(df: pd.DataFrame) -> pd.DataFrame:
    """Applies domain-stratified median imputation and Ridge regression tariff imputation."""
    imp_df = df.copy()

    imp_df["cost_was_missing"] = imp_df["freight_cost_inr"].isna().astype(int)
    imp_df["origin_hub"] = imp_df["origin_hub"].fillna("UNKNOWN_HUB")

    imp_df["distance_km"] = imp_df["distance_km"].fillna(
        imp_df.groupby("origin_hub")["distance_km"].transform("median")
    )
    imp_df["package_weight_kg"] = imp_df["package_weight_kg"].fillna(
        imp_df.groupby("shipping_mode")["package_weight_kg"].transform("median")
    )
    imp_df["actual_transit_hrs"] = imp_df["actual_transit_hrs"].fillna(
        imp_df.groupby(["shipping_mode", "origin_hub"])["actual_transit_hrs"].transform(
            "median"
        )
    )

    feature_cols = ["package_weight_kg", "distance_km", "shipping_mode"]
    X_encoded = pd.get_dummies(imp_df[feature_cols], drop_first=True)

    known_mask = imp_df["freight_cost_inr"].notna()
    missing_mask = ~known_mask

    if missing_mask.sum() > 0:
        reg_imputer = Ridge(alpha=1.0)
        reg_imputer.fit(
            X_encoded.loc[known_mask], imp_df.loc[known_mask, "freight_cost_inr"]
        )
        predicted_costs = reg_imputer.predict(X_encoded.loc[missing_mask])
        imp_df.loc[missing_mask, "freight_cost_inr"] = np.round(
            np.maximum(predicted_costs, 50.0), 2
        )

    assert imp_df.isna().sum().sum() == 0, "Residual NaN values detected post-imputation!"
    return imp_df


def detect_and_treat_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Rescales gram-vs-kg weight spikes and applies mode-stratified Winsorization."""
    out_df = df.copy()

    unit_error_mask = out_df["package_weight_kg"] > 250.0
    print(f"Rescaling {unit_error_mask.sum()} unit-entry weight anomalies (>250 kg).")
    out_df.loc[unit_error_mask, "package_weight_kg"] = np.round(
        out_df.loc[unit_error_mask, "package_weight_kg"] / 1000.0, 2
    )

    def winsorize_series(s: pd.Series) -> pd.Series:
        lower_cap, upper_cap = s.quantile(0.01), s.quantile(0.99)
        return s.clip(lower=lower_cap, upper=upper_cap)

    out_df["actual_transit_hrs_clean"] = out_df.groupby("shipping_mode")[
        "actual_transit_hrs"
    ].transform(winsorize_series)

    out_df["sla_variance_hrs"] = np.round(
        out_df["actual_transit_hrs_clean"] - out_df["scheduled_transit_hrs"], 2
    )
    out_df["late_delivery_risk"] = (out_df["sla_variance_hrs"] > 0).astype(int)

    return out_df


def build_and_run_preprocessing_pipeline(df: pd.DataFrame):
    """Executes leakage-free train/test split, scaling, and categorical encoding."""
    feature_cols = [
        "distance_km",
        "package_weight_kg",
        "freight_cost_inr",
        "actual_transit_hrs_clean",
        "scheduled_transit_hrs",
        "shipping_mode",
        "origin_hub",
        "cost_was_missing",
    ]
    X = df[feature_cols]
    y = df["late_delivery_risk"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    skewed_pipeline = Pipeline(
        steps=[
            ("log_transform", FunctionTransformer(np.log1p, validate=True)),
            ("robust_scaler", RobustScaler()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("minmax_dist", MinMaxScaler(), ["distance_km"]),
            (
                "skewed_cost_wt",
                skewed_pipeline,
                ["package_weight_kg", "freight_cost_inr"],
            ),
            (
                "zscore_time",
                StandardScaler(),
                ["actual_transit_hrs_clean", "scheduled_transit_hrs"],
            ),
            (
                "cat_ohe",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["shipping_mode", "origin_hub"],
            ),
            ("passthrough_flags", "passthrough", ["cost_was_missing"]),
        ],
        remainder="drop",
    )

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    out_feature_names = preprocessor.get_feature_names_out()
    X_train_df = pd.DataFrame(X_train_processed, columns=out_feature_names)

    print(
        f"Processed Training Matrix: {X_train_df.shape[0]:,} rows x {X_train_df.shape[1]} features"
    )
    return X_train_df, X_test_processed, y_train, y_test, preprocessor


if __name__ == "__main__":
    raw_df = simulate_logistics_ingestion()
    print(f"Raw dataset ingested: {raw_df.shape[0]:,} rows x {raw_df.shape[1]} columns")

    structured_df = audit_and_clean_structure(raw_df)
    imputed_df = impute_missing_logistics_data(structured_df)
    clean_outliers_df = detect_and_treat_outliers(imputed_df)
    X_train_ready, X_test_ready, y_train, y_test, fitted_pipeline = (
        build_and_run_preprocessing_pipeline(clean_outliers_df)
    )
