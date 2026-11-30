
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "clean" / "subscribers_clean.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("=" * 55)
    print("TATA PLAY CUSTOMER SEGMENTATION")
    print("=" * 55)

    # 1. Load cleaned subscriber data
    print("\nLoading subscriber data...")
    df = pd.read_csv(DATA_PATH)

    print("Dataset shape:", df.shape)

    # 2. Select features for customer segmentation
    features = [
        "tenure_months",
        "monthly_recharge_inr",
        "hours_watched_per_week",
        "support_calls_90d",
        "add_on_count",
        "channels_watched",
    ]

    X = df[features].copy()
    X = X.fillna(X.median(numeric_only=True))

    # 3. Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 4. Apply KMeans clustering
    print("\nTraining KMeans clustering model...")

    kmeans = KMeans(
        n_clusters=4,
        random_state=42,
        n_init=10
    )

    df["customer_segment"] = kmeans.fit_predict(X_scaled)

    # Save segmentation model and scaler
    joblib.dump(
        {"model": kmeans, "scaler": scaler, "features": features},
        OUTPUT_DIR / "customer_segmentation_model.joblib"
    )

    # 5. Create segment profiles
    profile = df.groupby("customer_segment").agg(
        subscriber_count=("subscriber_id", "count"),
        average_tenure=("tenure_months", "mean"),
        average_monthly_recharge=("monthly_recharge_inr", "mean"),
        average_hours_watched=("hours_watched_per_week", "mean"),
        average_support_calls=("support_calls_90d", "mean"),
        average_add_ons=("add_on_count", "mean"),
        churn_rate=("churned", "mean"),
    ).round(2)

    profile["churn_rate"] = (profile["churn_rate"] * 100).round(2)

    print("\nCUSTOMER SEGMENT PROFILES")
    print(profile.to_string())

    # Save subscriber segments and profiles
    df[["subscriber_id", "customer_segment", "churned"]].to_csv(
        OUTPUT_DIR / "customer_segments.csv",
        index=False
    )

    profile.to_csv(OUTPUT_DIR / "customer_segment_profiles.csv")

    # 6. Estimate revenue at risk from churned subscribers
    print("\nCalculating revenue at risk...")

    churned = df[df["churned"] == 1].copy()

    revenue_at_risk = churned["monthly_recharge_inr"].sum()

    print(
        "Estimated monthly revenue at risk: "
        f"INR {revenue_at_risk:,.2f}"
    )

    # 7. Train a recharge prediction regression model
    print("\nTraining monthly recharge regression model...")

    regression_features = [
        "tenure_months",
        "age",
        "add_on_count",
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
        "support_calls_90d",
    ]

    regression_data = df[
        regression_features + ["monthly_recharge_inr"]
    ].dropna()

    X_reg = regression_data[regression_features]
    y_reg = regression_data["monthly_recharge_inr"]

    regression_model = LinearRegression()
    regression_model.fit(X_reg, y_reg)

    predictions = regression_model.predict(X_reg)

    mae = mean_absolute_error(y_reg, predictions)
    rmse = np.sqrt(mean_squared_error(y_reg, predictions))
    r2 = r2_score(y_reg, predictions)

    print("\nREGRESSION MODEL RESULTS")
    print(f"MAE:  INR {mae:.2f}")
    print(f"RMSE: INR {rmse:.2f}")
    print(f"R-squared: {r2:.4f}")

    joblib.dump(
        regression_model,
        OUTPUT_DIR / "recharge_regression_model.joblib"
    )

    pd.DataFrame({
        "actual_recharge_inr": y_reg,
        "predicted_recharge_inr": predictions,
    }).to_csv(
        OUTPUT_DIR / "recharge_predictions.csv",
        index=False
    )

    # 8. Rank subscribers by estimated revenue at risk
    risk_ranking = df.copy()

    risk_ranking["estimated_monthly_revenue_at_risk"] = np.where(
        risk_ranking["churned"] == 1,
        risk_ranking["monthly_recharge_inr"],
        0
    )

    risk_ranking = risk_ranking.sort_values(
        by="estimated_monthly_revenue_at_risk",
        ascending=False
    )

    risk_ranking[
        [
            "subscriber_id",
            "customer_segment",
            "churned",
            "monthly_recharge_inr",
            "estimated_monthly_revenue_at_risk",
        ]
    ].to_csv(
        OUTPUT_DIR / "revenue_at_risk_ranking.csv",
        index=False
    )

    print("\nTop 10 subscribers by revenue at risk:")
    print(
        risk_ranking[
            [
                "subscriber_id",
                "monthly_recharge_inr",
                "estimated_monthly_revenue_at_risk",
            ]
        ].head(10).to_string(index=False)
    )

    print("\n" + "=" * 55)
    print("CUSTOMER SEGMENTATION COMPLETED!")
    print("=" * 55)

    print("\nSaved output files:")
    for filename in [
        "customer_segmentation_model.joblib",
        "customer_segments.csv",
        "customer_segment_profiles.csv",
        "recharge_regression_model.joblib",
        "recharge_predictions.csv",
        "revenue_at_risk_ranking.csv",
    ]:
        print(OUTPUT_DIR / filename)


if __name__ == "__main__":
    main()
