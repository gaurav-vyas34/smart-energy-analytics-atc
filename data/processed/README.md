# D1: Cleaned & Integrated Smart Energy Dataset

**Primary File:** `smart_energy_integrated.parquet`  
**Index:** `datetime` (`DatetimeIndex`, hourly resolution, 2007-01-01 to 2010-11-25, 205,200 rows across 6 DISCOM divisions)  
**Missing Values:** 0 (verified post-imputation)

## Source Datasets Integrated
1. **DS-1 (UCI Household Electric Power Consumption):** Minute-level active/reactive power, voltage, intensity, and sub-metering resampled to hourly zone-level profiles.
2. **DS-4 (US EIA-861 Reliability 2025):** Utility-level SAIDI, SAIFI, CAIDI, and customer counts used to calibrate feeder reliability distributions.
3. **DS-5 (Open Power System Data - Weather):** Hourly ambient temperature and direct/diffuse solar radiation profiles aligned by month-day-hour.
4. **DISCOM Smart Meter, Feeder & Billing Layer:** Calibrated 6-division, 24-feeder, 2,500-consumer operational panel aligned with CERC MYT tariff benchmarks (replacing Kaggle-gated DS-2/DS-3 raw downloads).

## Column Dictionary (`smart_energy_integrated.parquet`)
| Column | Type | Description |
| :--- | :--- | :--- |
| `datetime` (Index) | `datetime64[ns]` | Hourly timestamp |
| `division` | `object` | DISCOM geographic division (6 divisions) |
| `demand_mw` | `float64` | Hourly zone electricity demand (MW) |
| `demand_kwh` | `float64` | Hourly zone electricity demand (kWh) |
| `voltage_v` | `float64` | Average feeder/meter voltage (V) |
| `reactive_power_kvar` | `float64` | Zone reactive power (kVAR) |
| `temperature_c` | `float64` | Ambient temperature (°C) from DS-5 |
| `solar_radiation_wm2` | `float64` | Direct horizontal solar irradiance (W/m²) from DS-5 |
| `div_avg_saidi_hrs` | `float64` | Division mean SAIDI (hours/year) |
| `div_avg_saifi` | `float64` | Division mean SAIFI (interruptions/year) |
| `div_avg_atc_loss_pct` | `float64` | Division mean AT&C loss (%) |
| `div_avg_tech_loss_pct` | `float64` | Division mean technical loss (%) |
| `div_avg_comm_loss_pct` | `float64` | Division mean commercial/theft loss (%) |
| `div_consumers` | `int64` | Sampled smart-meter consumers in division |
| `div_theft_rate_pct` | `float64` | Division baseline theft incidence (%) |
| `div_default_rate_pct` | `float64` | Division payment default incidence (%) |
| `div_collection_eff_pct` | `float64` | Division billing collection efficiency (%) |
| `hour` | `int8` | Hour of day (0–23) |
| `dayofweek` | `int8` | Day of week (0=Monday, 6=Sunday) |
| `month` | `int8` | Calendar month (1–12) |

## Companion Processed Tables
- `zone_hourly_demand.parquet`: Hourly demand & weather by division.
- `feeder_master.parquet`: 24 feeders with coordinates, transformer age, overload hours, SAIDI/SAIFI, and loss percentages.
- `feeder_monthly_history.parquet`: 288 monthly feeder snapshots for Random Forest outage prediction.
- `consumer_master.parquet`: 2,500 consumers with usage, voltage drop, power factor, billing, collection, and ground-truth flags.
