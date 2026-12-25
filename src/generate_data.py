"""
Generate a realistic Cold-Chain Pharmaceutical & Perishable Cargo IoT dataset.

Each row represents one refrigerated shipment with:
- Logistics & environmental attributes (skewed cargo value, ambient temp, door opens, etc.)
- 24-hour IoT temperature readings (temp_h00 .. temp_h23) for 1D-CNN sequence modeling
- Telemetry summary features for tabular ML (Multiple Linear Regression, KNN, Softmax)
- Continuous target: potency_loss_pct (for Linear/Multiple Linear Regression & Gradient Descent)
- Multi-class target: risk_tier in {Safe, Warning, Critical} (for Softmax)
- Binary target: is_spoiled in {0, 1} (for ROC-AUC & KNN)
"""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_cold_chain_dataset(n_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    cargo_types = rng.choice(
        ["Vaccine_mRNA", "Insulin", "Biologics", "Fresh_Produce"],
        size=n_samples,
        p=[0.30, 0.25, 0.25, 0.20],
    )
    insulation_grade = rng.choice(
        ["Standard", "Enhanced", "Medical_VIP"],
        size=n_samples,
        p=[0.40, 0.35, 0.25],
    )

    # Skewed right-tailed monetary value (ideal to demonstrate log1p transformation)
    base_val = np.where(
        cargo_types == "Vaccine_mRNA",
        42000,
        np.where(cargo_types == "Biologics", 35000, np.where(cargo_types == "Insulin", 22000, 6500)),
    )
    cargo_value_usd = np.round(base_val * rng.lognormal(mean=0.0, sigma=0.55, size=n_samples), 2)

    transit_hours = np.round(rng.uniform(6.0, 48.0, size=n_samples), 1)
    ambient_temp_c = np.round(rng.normal(loc=30.0, scale=6.5, size=n_samples).clip(15.0, 46.0), 1)
    door_open_count = rng.poisson(lam=2.2, size=n_samples).clip(0, 12)
    cooling_unit_age_yrs = np.round(rng.uniform(0.5, 10.0, size=n_samples), 1)

    insulation_factor = np.where(
        insulation_grade == "Medical_VIP", 0.55, np.where(insulation_grade == "Enhanced", 0.78, 1.05)
    )

    # Simulate 24-hour IoT temperature curves [N, 24]
    hours = np.arange(24)
    temps = np.zeros((n_samples, 24), dtype=float)

    for i in range(n_samples):
        # Baseline refrigerated setpoint ~4.2 C
        curve = 4.0 + rng.normal(0.0, 0.45, size=24)

        # Gradual thermal drift from ambient heat, unit age, and insulation
        drift_slope = (
            max(0.0, (ambient_temp_c[i] - 24.0) * 0.012)
            + cooling_unit_age_yrs[i] * 0.018
        ) * insulation_factor[i]
        curve += drift_slope * hours

        # Local thermal spike events (e.g., door left open or compressor fault)
        # 1D-CNN will learn to detect these localized spike patterns!
        n_spikes = 0
        if door_open_count[i] >= 3 and rng.random() < 0.65:
            n_spikes += 1
        if cooling_unit_age_yrs[i] >= 6.5 and rng.random() < 0.55:
            n_spikes += 1
        if rng.random() < 0.12:
            n_spikes += 1

        for _ in range(n_spikes):
            center = rng.integers(2, 22)
            width = rng.uniform(1.1, 2.6)
            amp = rng.uniform(2.8, 8.5) * insulation_factor[i]
            curve += amp * np.exp(-0.5 * ((hours - center) / width) ** 2)

        temps[i] = np.round(curve.clip(0.5, 24.0), 2)

    # Telemetry summaries derived from the 24-hr curve
    mean_temp_c = np.round(temps.mean(axis=1), 2)
    max_temp_c = np.round(temps.max(axis=1), 2)
    temp_std_c = np.round(temps.std(axis=1), 2)
    # Each hourly reading > 8.0 C contributes degree-minutes (60 mins per hour slot)
    excess_deg = np.maximum(0.0, temps - 8.0)
    cumulative_degree_mins = np.round(excess_deg.sum(axis=1) * 60.0, 1)

    # Continuous target: vaccine/cargo potency loss (%)
    cargo_sensitivity = np.where(
        cargo_types == "Vaccine_mRNA",
        1.20,
        np.where(cargo_types == "Biologics", 1.05, np.where(cargo_types == "Insulin", 0.90, 0.75)),
    )

    potency_signal = (
        0.0052 * cumulative_degree_mins
        + 1.35 * np.maximum(0.0, max_temp_c - 7.5)
        + 0.75 * door_open_count
        + 0.20 * np.maximum(0.0, ambient_temp_c - 25.0)
        + 0.10 * transit_hours
        + 0.35 * cooling_unit_age_yrs
        + 1.10 * temp_std_c
    ) * cargo_sensitivity

    # Add realistic measurement noise
    potency_loss_pct = np.round((potency_signal + rng.normal(0.0, 3.2, size=n_samples)).clip(0.0, 100.0), 2)

    # Multi-class target (Softmax): Safe (0), Warning (1), Critical (2)
    risk_tier = np.where(potency_loss_pct >= 26.0, 2, np.where(potency_loss_pct >= 13.0, 1, 0))
    risk_label = np.where(risk_tier == 2, "Critical", np.where(risk_tier == 1, "Warning", "Safe"))

    # Binary target (ROC-AUC / KNN): Spoiled = Critical tier (~18-22% positive class)
    is_spoiled = (risk_tier == 2).astype(int)

    df = pd.DataFrame(
        {
            "shipment_id": [f"SHIP-{i+1:04d}" for i in range(n_samples)],
            "cargo_type": cargo_types,
            "insulation_grade": insulation_grade,
            "cargo_value_usd": cargo_value_usd,
            "transit_hours": transit_hours,
            "ambient_temp_c": ambient_temp_c,
            "door_open_count": door_open_count,
            "cooling_unit_age_yrs": cooling_unit_age_yrs,
            "mean_temp_c": mean_temp_c,
            "max_temp_c": max_temp_c,
            "temp_std_c": temp_std_c,
            "cumulative_degree_mins": cumulative_degree_mins,
            "potency_loss_pct": potency_loss_pct,
            "risk_tier": risk_tier,
            "risk_label": risk_label,
            "is_spoiled": is_spoiled,
        }
    )

    for h in range(24):
        df[f"temp_h{h:02d}"] = temps[:, h]

    return df


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent.parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = generate_cold_chain_dataset(n_samples=2000, seed=42)
    out_path = out_dir / "cold_chain_shipments.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows x {df.shape[1]} cols to {out_path}")
    print("Risk label distribution:\n", df["risk_label"].value_counts())
    print("Spoilage rate:", f"{df['is_spoiled'].mean():.2%}")
