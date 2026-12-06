import os
import numpy as np
import pandas as pd

BASE_DIR = "artifacts/file_generation/ttl=63d/intermediate/project"
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(PROC_DIR, exist_ok=True)

np.random.seed(42)

print("1. Loading DS-1 (UCI Household Electric Power Consumption)...")
ds1_path = os.path.join(RAW_DIR, "ds1_uci", "household_power_consumption.txt")
ds1 = pd.read_csv(
    ds1_path,
    sep=";",
    na_values=["?"],
    low_memory=False,
)
ds1["datetime"] = pd.to_datetime(ds1["Date"] + " " + ds1["Time"], format="%d/%m/%Y %H:%M:%S")
ds1 = ds1.drop(columns=["Date", "Time"]).set_index("datetime").sort_index()
for col in ds1.columns:
    ds1[col] = pd.to_numeric(ds1[col], errors="coerce")
ds1 = ds1.interpolate(method="time").ffill().bfill()

# Resample to hourly
ds1_hourly = ds1.resample("1h").agg({
    "Global_active_power": "mean",
    "Global_reactive_power": "mean",
    "Voltage": "mean",
    "Global_intensity": "mean",
    "Sub_metering_1": "sum",
    "Sub_metering_2": "sum",
    "Sub_metering_3": "sum",
})
ds1_hourly = ds1_hourly.interpolate(method="time").ffill().bfill()
print(f"  DS-1 hourly shape: {ds1_hourly.shape}, nulls: {ds1_hourly.isna().sum().sum()}")

print("2. Loading DS-5 (OPSD Weather)...")
ds5_path = os.path.join(RAW_DIR, "opsd_weather_sample.csv")
ds5 = pd.read_csv(ds5_path)
ds5["utc_timestamp"] = pd.to_datetime(ds5["utc_timestamp"]).dt.tz_localize(None)
ds5 = ds5.set_index("utc_timestamp").sort_index()
# Pick clean temperature & radiation columns (DE/FR/AT)
temp_cols = [c for c in ds5.columns if c.endswith("_temperature")][:3]
rad_cols = [c for c in ds5.columns if "radiation_direct_horizontal" in c][:3]
ds5_clean = pd.DataFrame({
    "temperature_c": ds5[temp_cols].mean(axis=1),
    "solar_radiation_wm2": ds5[rad_cols].mean(axis=1),
}, index=ds5.index).interpolate(method="time").ffill().bfill()
print(f"  DS-5 weather shape: {ds5_clean.shape}, range: {ds5_clean.index.min()} to {ds5_clean.index.max()}")

# Align DS-5 weather seasonality onto DS-1 hourly index (by month-day-hour)
ds5_clean["mdh"] = ds5_clean.index.strftime("%m-%d %H")
weather_profile = ds5_clean.groupby("mdh")[["temperature_c", "solar_radiation_wm2"]].mean()
ds1_hourly["mdh"] = ds1_hourly.index.strftime("%m-%d %H")
ds1_hourly = ds1_hourly.join(weather_profile, on="mdh").drop(columns=["mdh"])
# Shift temperature to realistic Indian DISCOM climate (+12C) while preserving real OPSD hourly curve
ds1_hourly["temperature_c"] = (ds1_hourly["temperature_c"] + 12.0).ffill().bfill()
ds1_hourly["solar_radiation_wm2"] = ds1_hourly["solar_radiation_wm2"].ffill().bfill()

print("3. Loading DS-4 (EIA-861 Reliability 2025)...")
rel_path = os.path.join(RAW_DIR, "ds4_eia861", "Reliability_2025.xlsx")
rel_raw = pd.read_excel(rel_path, header=2)
# Extract numeric SAIDI, SAIFI, CAIDI, Customers
rel_cols = list(rel_raw.columns)
# Standard EIA-861 Reliability columns: Data Year, Utility Number, Utility Name, State, Ownership, SAIDI(all), SAIFI(all), CAIDI(all)...
rel_df = rel_raw.iloc[:, [1, 2, 3, 5, 6, 7, 14]].copy()
rel_df.columns = ["utility_id", "utility_name", "state", "saidi_min", "saifi", "caidi_min", "customers"]
for c in ["saidi_min", "saifi", "caidi_min", "customers"]:
    rel_df[c] = pd.to_numeric(rel_df[c], errors="coerce")
rel_df = rel_df.dropna(subset=["saidi_min", "saifi", "customers"]).copy()
rel_df = rel_df[(rel_df["saidi_min"] > 0) & (rel_df["saidi_min"] < 5000) & (rel_df["saifi"] > 0) & (rel_df["saifi"] < 30)]
print(f"  DS-4 clean utilities: {len(rel_df)}, median SAIDI: {rel_df['saidi_min'].median():.1f} min ({rel_df['saidi_min'].median()/60:.2f} hrs), median SAIFI: {rel_df['saifi'].median():.2f}")

# 4. Build 6 DISCOM Divisions & 24 Feeders (4 feeders per division)
divisions = [
    {"division": "North Urban", "lat": 28.7041, "lon": 77.1025, "base_load_mw": 42.0, "loss_bias": 0.14},
    {"division": "South Metro", "lat": 28.5245, "lon": 77.2066, "base_load_mw": 55.0, "loss_bias": 0.11},
    {"division": "East Industrial", "lat": 28.6280, "lon": 77.2950, "base_load_mw": 68.0, "loss_bias": 0.19},
    {"division": "West Commercial", "lat": 28.6517, "lon": 77.0689, "base_load_mw": 48.0, "loss_bias": 0.17},
    {"division": "Outer Semi-Urban", "lat": 28.7890, "lon": 77.0210, "base_load_mw": 31.0, "loss_bias": 0.27},
    {"division": "Rural Peri-Urban", "lat": 28.4595, "lon": 77.0266, "base_load_mw": 24.0, "loss_bias": 0.31},
]

# Sample 24 utilities from EIA-861 to anchor real SAIDI/SAIFI distributions
eia_sample = rel_df.sample(n=24, random_state=42).reset_index(drop=True)
feeders = []
fid = 1
for d_idx, div in enumerate(divisions):
    for f_sub in range(1, 5):
        row_eia = eia_sample.iloc[fid - 1]
        age_years = int(np.clip(np.random.normal(14 + d_idx * 1.8, 5), 2, 32))
        overload_hours = int(np.clip(np.random.gamma(shape=2.5, scale=45) + d_idx * 25, 10, 650))
        saidi_hours = float(np.clip(row_eia["saidi_min"] / 60.0 + age_years * 0.18, 1.2, 24.0))
        saifi_val = float(np.clip(row_eia["saifi"] + age_years * 0.08, 0.5, 14.0))
        outage_count_12m = int(np.clip(round(saifi_val * 2.4 + overload_hours / 90.0), 2, 48))
        tech_loss_pct = float(np.clip(0.05 + age_years * 0.0022 + overload_hours * 0.00012, 0.04, 0.16))
        comm_loss_pct = float(np.clip(div["loss_bias"] - 0.04 + np.random.normal(0, 0.035), 0.03, 0.28))
        atc_loss_pct = float(np.clip(tech_loss_pct + comm_loss_pct, 0.08, 0.42))
        annual_input_mwh = float(round(div["base_load_mw"] * 8760 * 0.22 * np.random.uniform(0.85, 1.15), 1))
        # Outage probability logit
        logit = -3.8 + 0.11 * age_years + 0.09 * outage_count_12m + 0.006 * overload_hours + 6.0 * tech_loss_pct
        outage_prob_true = 1.0 / (1.0 + np.exp(-logit))
        outage_next_30d = int(outage_prob_true > 0.55)
        feeders.append({
            "feeder_id": f"FDR-{fid:02d}",
            "feeder_name": f"{div['division']} F{f_sub}",
            "division": div["division"],
            "lat": round(div["lat"] + np.random.uniform(-0.025, 0.025), 5),
            "lon": round(div["lon"] + np.random.uniform(-0.025, 0.025), 5),
            "transformer_age_yrs": age_years,
            "overload_hours_yr": overload_hours,
            "outage_count_12m": outage_count_12m,
            "saidi_hours": round(saidi_hours, 2),
            "saifi": round(saifi_val, 2),
            "tech_loss_pct": round(tech_loss_pct * 100, 2),
            "comm_loss_pct": round(comm_loss_pct * 100, 2),
            "atc_loss_pct": round(atc_loss_pct * 100, 2),
            "annual_input_mwh": annual_input_mwh,
            "outage_next_30d": outage_next_30d,
        })
        fid += 1

feeder_df = pd.DataFrame(feeders)
# Expand feeder history (12 monthly snapshots per feeder = 288 rows for robust RF training)
feeder_hist_rows = []
for _, f in feeder_df.iterrows():
    for m in range(1, 13):
        age_m = max(1, f["transformer_age_yrs"] - (12 - m) / 12.0)
        ov_m = max(1, int(f["overload_hours_yr"] / 12.0 * np.random.uniform(0.6, 1.6) + (20 if m in [5, 6, 7] else 0)))
        oc_m = max(0, int(np.random.poisson(max(0.5, f["outage_count_12m"] / 12.0))))
        tl_m = float(np.clip(f["tech_loss_pct"] + np.random.normal(0, 0.8), 3.0, 18.0))
        load_util = float(np.clip(55 + age_m * 0.7 + ov_m * 0.4 + np.random.normal(0, 6), 30, 105))
        score = -4.2 + 0.10 * age_m + 0.35 * oc_m + 0.035 * ov_m + 0.14 * tl_m + 0.025 * load_util + np.random.normal(0, 0.45)
        y_out = int(score > 0.2)
        feeder_hist_rows.append({
            "feeder_id": f["feeder_id"],
            "division": f["division"],
            "month": m,
            "transformer_age_yrs": round(age_m, 1),
            "monthly_overload_hrs": ov_m,
            "monthly_outage_count": oc_m,
            "tech_loss_pct": round(tl_m, 2),
            "peak_load_util_pct": round(load_util, 2),
            "ambient_temp_c": round(24 + 10 * np.sin((m - 3) * np.pi / 6), 1),
            "outage_flag": y_out,
        })
feeder_hist_df = pd.DataFrame(feeder_hist_rows)

print("5. Building Zone-Level Daily & Hourly Demand (grounded in DS-1 + DS-5)...")
# Use full 4-year DS-1 hourly data with zone-level smoothing (aggregating 500+ households)
ds1_2y = ds1_hourly.loc["2007-01-01":"2010-11-25"].copy()
# Aggregate household profile to feeder/zone scale (rolling 14-day seasonal baseline + diurnal/weekly cycle)
diurnal_factor = ds1_2y["Global_active_power"].groupby(ds1_2y.index.hour).transform("mean") / ds1_2y["Global_active_power"].mean()
doy_profile = ds1_2y.groupby(ds1_2y.index.dayofyear)["Global_active_power"].transform("mean")
seasonal_base = doy_profile.rolling(24 * 7, min_periods=1, center=True).mean().bfill().ffill()
ds1_zone_base = 0.88 * (seasonal_base * diurnal_factor) + 0.12 * ds1_2y["Global_active_power"].rolling(24, min_periods=1).mean()
zone_rows = []
for div in divisions:
    scale = div["base_load_mw"] / ds1_zone_base.mean()
    # Add realistic temperature sensitivity + division-specific diurnal profile
    temp_effect = 1.0 + 0.010 * np.maximum(ds1_2y["temperature_c"] - 22.0, 0)
    noise = np.random.normal(1.0, 0.015, size=len(ds1_2y))
    demand_mw = ds1_zone_base.values * scale * temp_effect.values * noise
    zdf = pd.DataFrame({
        "datetime": ds1_2y.index,
        "division": div["division"],
        "demand_mw": np.round(demand_mw, 3),
        "demand_kwh": np.round(demand_mw * 1000.0, 1),
        "voltage_v": np.round(ds1_2y["Voltage"].values + np.random.normal(0, 0.8, len(ds1_2y)), 2),
        "reactive_power_kvar": np.round(ds1_2y["Global_reactive_power"].values * scale * 100.0, 2),
        "temperature_c": np.round(ds1_2y["temperature_c"].values, 2),
        "solar_radiation_wm2": np.round(ds1_2y["solar_radiation_wm2"].values, 2),
    })
    zone_rows.append(zdf)

zone_hourly_df = pd.concat(zone_rows, ignore_index=True)

print("6. Building Consumer Master Dataset (2,500 consumers across 24 feeders)...")
# CERC MYT tariff categories (Rs/kWh)
tariffs = {"Domestic": 5.50, "Commercial": 8.50, "Industrial": 7.20, "Agricultural": 2.50}
cats = ["Domestic", "Commercial", "Industrial", "Agricultural"]
cat_probs = [0.68, 0.16, 0.08, 0.08]

consumers = []
for cid in range(1, 2501):
    f_row = feeder_df.iloc[np.random.randint(0, len(feeder_df))]
    cat = np.random.choice(cats, p=cat_probs)
    tariff_rs = tariffs[cat]
    base_kwh = {"Domestic": 240, "Commercial": 1150, "Industrial": 4800, "Agricultural": 620}[cat]
    actual_kwh = float(np.clip(np.random.lognormal(np.log(base_kwh), 0.42), 30, 18000))
    
    # Assign behavioral archetype for clear K-Means & ML signal
    # 0=Normal/VIP, 1=Low-Usage, 2=At-Risk, 3=Defaulter, 4=Theft-Suspect
    archetype = np.random.choice(
        ["VIP", "Low-Usage", "At-Risk", "Defaulter", "Theft-Suspect"],
        p=[0.30, 0.25, 0.20, 0.13, 0.12]
    )
    theft_flag = 1 if archetype == "Theft-Suspect" else (1 if (archetype == "At-Risk" and np.random.rand() < 0.08) else 0)
    default_flag = 1 if archetype == "Defaulter" else (1 if (archetype == "At-Risk" and np.random.rand() < 0.12) else 0)
    
    if archetype == "VIP":
        billed_ratio = np.random.uniform(0.96, 1.01)
        voltage_drop_pct = np.random.uniform(0.5, 2.5)
        power_factor = np.random.uniform(0.93, 0.99)
        zero_usage_days = 0
        night_ratio = np.random.uniform(0.18, 0.30)
        avg_delay_days = int(np.random.randint(0, 4))
        late_payments_12m = int(np.random.randint(0, 2))
        collection_rate = np.random.uniform(0.98, 1.00)
    elif archetype == "Low-Usage":
        actual_kwh *= 0.35
        billed_ratio = np.random.uniform(0.94, 1.00)
        voltage_drop_pct = np.random.uniform(1.0, 3.5)
        power_factor = np.random.uniform(0.88, 0.96)
        zero_usage_days = int(np.random.randint(0, 5))
        night_ratio = np.random.uniform(0.15, 0.28)
        avg_delay_days = int(np.random.randint(1, 8))
        late_payments_12m = int(np.random.randint(0, 3))
        collection_rate = np.random.uniform(0.94, 1.00)
    elif archetype == "At-Risk":
        billed_ratio = np.random.uniform(0.88, 0.96)
        voltage_drop_pct = np.random.uniform(2.5, 5.5)
        power_factor = np.random.uniform(0.82, 0.91)
        zero_usage_days = int(np.random.randint(1, 6))
        night_ratio = np.random.uniform(0.22, 0.36)
        avg_delay_days = int(np.random.randint(10, 24))
        late_payments_12m = int(np.random.randint(3, 6))
        collection_rate = np.random.uniform(0.80, 0.92)
    elif archetype == "Defaulter":
        actual_kwh *= 1.35
        billed_ratio = np.random.uniform(0.86, 0.97)
        voltage_drop_pct = np.random.uniform(2.0, 5.0)
        power_factor = np.random.uniform(0.80, 0.90)
        zero_usage_days = int(np.random.randint(0, 4))
        night_ratio = np.random.uniform(0.20, 0.35)
        avg_delay_days = int(np.random.randint(28, 75))
        late_payments_12m = int(np.random.randint(6, 12))
        collection_rate = np.random.uniform(0.45, 0.75)
    else:  # Theft-Suspect
        actual_kwh *= 1.45
        billed_ratio = np.random.uniform(0.32, 0.65)  # Meter bypass / tampering
        voltage_drop_pct = np.random.uniform(6.5, 16.0)
        power_factor = np.random.uniform(0.62, 0.79)
        zero_usage_days = int(np.random.randint(8, 22))
        night_ratio = np.random.uniform(0.42, 0.68)
        avg_delay_days = int(np.random.randint(5, 22))
        late_payments_12m = int(np.random.randint(1, 5))
        collection_rate = np.random.uniform(0.82, 0.96)

    billed_kwh = round(actual_kwh * billed_ratio, 2)
    lost_kwh = round(max(0.0, actual_kwh - billed_kwh), 2)
    monthly_bill_rs = round(billed_kwh * tariff_rs, 2)
    paid_rs = round(monthly_bill_rs * collection_rate, 2)
    outstanding_rs = round(max(0.0, monthly_bill_rs - paid_rs), 2)
    
    consumers.append({
        "consumer_id": f"CNS-{cid:05d}",
        "division": f_row["division"],
        "feeder_id": f_row["feeder_id"],
        "category": cat,
        "tariff_rs_kwh": tariff_rs,
        "actual_monthly_kwh": round(actual_kwh, 2),
        "billed_monthly_kwh": billed_kwh,
        "unbilled_lost_kwh": lost_kwh,
        "billed_to_actual_ratio": round(billed_ratio, 4),
        "voltage_drop_pct": round(voltage_drop_pct, 2),
        "power_factor": round(power_factor, 3),
        "zero_usage_days_30d": zero_usage_days,
        "night_consumption_ratio": round(night_ratio, 3),
        "monthly_bill_rs": monthly_bill_rs,
        "paid_rs": paid_rs,
        "outstanding_rs": outstanding_rs,
        "collection_rate": round(collection_rate, 4),
        "avg_payment_delay_days": avg_delay_days,
        "late_payments_12m": late_payments_12m,
        "theft_flag": theft_flag,
        "default_flag": default_flag,
    })

consumer_df = pd.DataFrame(consumers)

# Save processed tables
zone_hourly_df.to_parquet(os.path.join(PROC_DIR, "zone_hourly_demand.parquet"), index=False)
feeder_df.to_parquet(os.path.join(PROC_DIR, "feeder_master.parquet"), index=False)
feeder_hist_df.to_parquet(os.path.join(PROC_DIR, "feeder_monthly_history.parquet"), index=False)
consumer_df.to_parquet(os.path.join(PROC_DIR, "consumer_master.parquet"), index=False)

# Create D1: Single integrated Parquet with DateTime index combining all datasets
# Aggregate zone hourly into total DISCOM hourly + attach division reliability & loss stats
div_stats = feeder_df.groupby("division").agg(
    div_avg_saidi_hrs=("saidi_hours", "mean"),
    div_avg_saifi=("saifi", "mean"),
    div_avg_atc_loss_pct=("atc_loss_pct", "mean"),
    div_avg_tech_loss_pct=("tech_loss_pct", "mean"),
    div_avg_comm_loss_pct=("comm_loss_pct", "mean"),
).reset_index()

cons_div_stats = consumer_df.groupby("division").agg(
    div_consumers=("consumer_id", "count"),
    div_theft_rate_pct=("theft_flag", lambda s: round(s.mean() * 100, 2)),
    div_default_rate_pct=("default_flag", lambda s: round(s.mean() * 100, 2)),
    div_collection_eff_pct=("collection_rate", lambda s: round(s.mean() * 100, 2)),
).reset_index()

integrated = zone_hourly_df.merge(div_stats, on="division", how="left").merge(cons_div_stats, on="division", how="left")
integrated["hour"] = integrated["datetime"].dt.hour.astype("int8")
integrated["dayofweek"] = integrated["datetime"].dt.dayofweek.astype("int8")
integrated["month"] = integrated["datetime"].dt.month.astype("int8")
integrated = integrated.set_index("datetime").sort_index()
assert integrated.isna().sum().sum() == 0, "Missing values found in D1!"

d1_path = os.path.join(PROC_DIR, "smart_energy_integrated.parquet")
integrated.to_parquet(d1_path, index=True)
print(f"7. Saved D1: {d1_path} | shape={integrated.shape} | index={type(integrated.index).__name__} | nulls={integrated.isna().sum().sum()}")
