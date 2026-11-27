# -*- coding: utf-8 -*-
"""
CSP Soiling, Thermal Energy Storage (TES) & Cleaning Optimization Tool
Tailored for Industrial Process Heat & Power Plants in Egypt & the MENA Region.

Primary Scientific Framework:
- [P23] Picotti et al. (2023), Solar Energy 263:111945 (arXiv:2304.11814) -> Soiling & Reflectance Physics
- [A23] Anderson et al. (2023), Applied Energy (arXiv:2306.06106) -> Field Heat, TES, Cleaning & Cost Optimization
- [EB22] El Boujdaini et al. (2022) -> MENA Rain Cleaning Threshold Reference (Morocco)
"""

import io
import math
import datetime
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy.optimize import minimize
import streamlit as st

# ==============================================================================
# 1. PAGE CONFIGURATION & CUSTOM STYLING
# ==============================================================================
st.set_page_config(
    page_title="CSP Soiling & TES Optimizer | MENA Edition",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {font-size: 2.1rem; font-weight: 700; color: #1E3A8A; margin-bottom: 0.2rem;}
    .sub-header {font-size: 1.05rem; color: #475569; margin-bottom: 1.5rem;}
    .metric-card {background-color: #F8FAFC; padding: 15px; border-radius: 10px; border-left: 5px solid #2563EB;}
    .warning-box {background-color: #FEF3C7; padding: 15px; border-radius: 8px; border-left: 5px solid #D97706; color: #92400E;}
    .info-box {background-color: #EFF6FF; padding: 15px; border-radius: 8px; border-left: 5px solid #2563EB; color: #1E40AF;}
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. SCIENTIFIC CONSTANTS & REFERENCES
# ==============================================================================
PHI_REF_DEFAULT = 15.0        # [P23] Standard incidence angle of D&S portable reflectometer (deg)
PHI_MIN_VALID = 1.0           # [P23] Eq. 5 validity lower bound (deg)
RHO_THRESHOLD_DEFAULT = 0.80  # Operational reflectance threshold for cleaning trigger
ETA_CLEAN_DEFAULT = 0.99      # [A23] Table 3: High-pressure water + brush cleaning efficiency

# ==============================================================================
# 3. DATA STRUCTURES (DATACLASSES)
# ==============================================================================
@dataclass
class Plant:
    area_m2: float
    eta_opt: float | pd.Series      # Optical efficiency EXCLUDING mirror reflectance
    q_loss_kw: float                # Constant thermal losses [A23] Eq. 28
    demand_kw: float | pd.Series    # Industrial thermal demand [A23] Eq. 24
    s_max_kwh: float                # TES capacity (kWh_th)
    q_max_kw: Optional[float] = None
    s0_kwh: float = 0.0

@dataclass
class CleaningPolicy:
    kind: str = "threshold"         # "threshold" or "fixed"
    rho_threshold: float = RHO_THRESHOLD_DEFAULT
    cleans_per_year: Optional[int] = None
    clean_hour: int = 0             # [A23] Sec 3.3.1: Instantaneous cleaning at midnight
    eta_cl: float = ETA_CLEAN_DEFAULT

@dataclass
class Economics:
    heat_value_per_kwh: float       # Displaced fuel/heat value (local currency/kWh_th) [A23] Eq. 22
    c_truck: float = 0.0
    truck_life_years: float = 10.0
    c_salary: float = 0.0
    c_maint: float = 0.0
    n_crews: int = 1
    c_water_fuel_per_m2: float = 0.0

@dataclass
class RainRule:
    daily_threshold_mm: Optional[float] = None
    efficiency: float = 0.0

@dataclass
class ConstantMeanParams:
    mu: float                       # Effective deposition rate mu_tilde (per step dt)
    sigma_dep: float                # Deposition uncertainty std dev (per step dt)
    dt_hours: float
    rho0: float                     # Clean mirror reflectance
    second_surface: bool = True
    phi_ref_deg: float = PHI_REF_DEFAULT
    pm_label: str = "PM10"
    mu_ci: Optional[Tuple[float, float]] = None
    sigma_ci: Optional[Tuple[float, float]] = None

@dataclass
class Campaign:
    refl: pd.DataFrame
    pm: pd.Series
    tilt_deg: float | pd.Series
    name: str = "campaign"

@dataclass
class Results:
    ts: pd.DataFrame
    summary: Dict[str, float]
    cleaning_events: List[pd.Timestamp]
    daily_loss: pd.DataFrame

# ==============================================================================
# 4. CORE PHYSICS & MATHEMATICAL ENGINE ([P23] & [A23])
# ==============================================================================
def _time_step_hours(index: pd.DatetimeIndex) -> float:
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("Time index must be a valid DatetimeIndex.")
    d = np.diff(index.values).astype("timedelta64[s]").astype(float)
    if len(d) == 0 or not np.allclose(d, d[0]):
        raise ValueError("Time step must be strictly uniform (e.g., 1 hour). Avoid Daylight Saving Time (DST) shifts.")
    return float(d[0]) / 3600.0

def incidence_factor_h(phi_deg, second_surface: bool = True) -> np.ndarray:
    """Optical path amplification factor h(phi) [P23] Eq. 5."""
    phi = np.minimum(np.asarray(phi_deg, float), 89.0)
    rad = np.radians(phi)
    if second_surface:
        return 2.0 / np.cos(np.radians(np.maximum(phi, PHI_MIN_VALID)))
    return (1.0 + np.sin(rad)) / np.cos(rad)

def _a_series(pm: np.ndarray, tilt_deg: np.ndarray) -> np.ndarray:
    """Effective gravitational dust exposure: PM * cos(tilt) [P23] Eq. 17/30."""
    return np.asarray(pm, float) * np.clip(np.cos(np.radians(np.asarray(tilt_deg, float))), 0.0, None)

def _pairs_from_campaign(c: Campaign, dt_h: float):
    idx = c.pm.index
    if abs(_time_step_hours(idx) - dt_h) > 1e-9:
        raise ValueError("All calibration campaigns must share the exact same time step dt.")
    tilt = (c.tilt_deg.reindex(idx).to_numpy(float) if isinstance(c.tilt_deg, pd.Series)
            else np.full(len(idx), float(c.tilt_deg)))
    a = _a_series(c.pm.to_numpy(float), tilt)
    r = c.refl.sort_index()
    out = []
    t = r.index
    for i in range(1, len(t)):
        if "use" in r.columns and not (bool(r["use"].iloc[i]) and bool(r["use"].iloc[i - 1])):
            continue
        m = (idx >= t[i - 1]) & (idx < t[i])
        if not m.any():
            continue
        out.append((
            float(r["r"].iloc[i] - r["r"].iloc[i - 1]),
            float(a[m].sum()),
            float((a[m] ** 2).sum()),
            float(r["sigma_r"].iloc[i] ** 2 + r["sigma_r"].iloc[i - 1] ** 2)
        ))
    return out

def _nll(x: np.ndarray, d: np.ndarray, b: float) -> float:
    """Negative Log-Likelihood function [P23] Eq. 27."""
    mu, sig = math.exp(x[0]), math.exp(x[1])
    dr, s1, s2, vm = d[:, 0], d[:, 1], d[:, 2], d[:, 3]
    mean = -mu * b * s1
    var = sig ** 2 * b ** 2 * s2 + vm
    if np.any(var <= 0):
        return 1e12
    return float(np.sum(0.5 * np.log(2 * math.pi) + 0.5 * np.log(var) + (dr - mean) ** 2 / (2 * var)))

def _num_hess(f, x: np.ndarray, h: float = 1e-3) -> np.ndarray:
    n = len(x)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            def sh(si, sj):
                y = x.copy(); y[i] += si * h; y[j] += sj * h
                return f(y)
            H[i, j] = H[j, i] = (sh(1, 1) - sh(1, -1) - sh(-1, 1) + sh(-1, -1)) / (4 * h * h)
    return H

def fit_constant_mean(campaigns: Sequence[Campaign], rho0: float, dt_hours: Optional[float] = None,
                      phi_ref_deg: float = PHI_REF_DEFAULT, second_surface: bool = True,
                      pm_label: str = "PM10") -> ConstantMeanParams:
    """Calibrates local deposition rate (mu_tilde) and uncertainty (sigma_dep) via MLE [P23]."""
    dt_h = dt_hours if dt_hours is not None else _time_step_hours(campaigns[0].pm.index)
    b = rho0 * float(incidence_factor_h(phi_ref_deg, second_surface))
    rows = []
    for c in campaigns:
        rows += _pairs_from_campaign(c, dt_h)
    if len(rows) < 3:
        raise ValueError("Insufficient reflectance measurement intervals for calibration (minimum 3 pairs required).")
    d = np.array(rows)
    mu0 = max(-float(np.sum(d[:, 0] * d[:, 1]) / (b * np.sum(d[:, 1] ** 2))), 1e-12)
    best = None
    for s_scale in (0.1, 0.5, 1.0):
        x0 = np.array([math.log(mu0), math.log(max(s_scale * mu0, 1e-12))])
        res = minimize(_nll, x0, args=(d, b), method="Nelder-Mead",
                       options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 4000})
        if best is None or res.fun < best.fun:
            best = res
    xh = best.x
    mu_ci = sg_ci = None
    try:
        H = _num_hess(lambda y: _nll(y, d, b), xh)
        cov = np.linalg.inv(H)
        se = np.sqrt(np.diag(cov))
        if np.all(np.isfinite(se)) and np.all(np.diag(cov) > 0):
            mu_ci = (math.exp(xh[0] - 1.96 * se[0]), math.exp(xh[0] + 1.96 * se[0]))
            sg_ci = (math.exp(xh[1] - 1.96 * se[1]), math.exp(xh[1] + 1.96 * se[1]))
    except np.linalg.LinAlgError:
        pass
    return ConstantMeanParams(
        mu=float(math.exp(xh[0])), sigma_dep=float(math.exp(xh[1])), dt_hours=dt_h, rho0=rho0,
        second_surface=second_surface, phi_ref_deg=phi_ref_deg, pm_label=pm_label,
        mu_ci=mu_ci, sigma_ci=sg_ci
    )

def predict_campaign(c: Campaign, p: ConstantMeanParams) -> pd.DataFrame:
    """Validates calibrated model on an independent campaign and computes RMSE."""
    idx = c.pm.index
    tilt = (c.tilt_deg.reindex(idx).to_numpy(float) if isinstance(c.tilt_deg, pd.Series)
            else np.full(len(idx), float(c.tilt_deg)))
    a = _a_series(c.pm.to_numpy(float), tilt)
    b = p.rho0 * float(incidence_factor_h(p.phi_ref_deg, p.second_surface))
    r = c.refl.sort_index()
    t0 = r.index[0]
    rows = []
    for t in r.index:
        m = (idx >= t0) & (idx < t)
        rows.append(float(r["r"].iloc[0]) - b * p.mu * float(a[m].sum()))
    out = pd.DataFrame({"r_meas": r["r"].to_numpy(float), "r_pred": rows}, index=r.index)
    out["rmse_pp"] = 100.0 * float(np.sqrt(np.mean((out["r_pred"] - out["r_meas"]) ** 2)))
    return out

def simulate_constant_mean(met: pd.DataFrame, p: ConstantMeanParams, pol: CleaningPolicy,
                           rain: Optional[RainRule]):
    """Simulates mirror soiling accumulation and cleaning events over time."""
    dt_h = _time_step_hours(met.index)
    if abs(dt_h - p.dt_hours) > 1e-9:
        raise ValueError(f"Operation time step ({dt_h}h) must match calibration time step ({p.dt_hours}h).")
    nt = len(met)
    a = _a_series(met["pm"].to_numpy(float), met["tilt_deg"].to_numpy(float))
    aoi = met["aoi_deg"].to_numpy(float)
    h_t = incidence_factor_h(aoi, p.second_surface)
    h_ref = float(incidence_factor_h(p.phi_ref_deg, p.second_surface))

    clean_flag = np.zeros(nt, bool)
    if pol.kind == "fixed":
        dtd = 24.0 / dt_h
        dk = 365.0 * dtd / pol.cleans_per_year
        for i in {1} | {math.ceil(i * dk) for i in range(1, pol.cleans_per_year)}:
            if 1 <= i <= nt:
                clean_flag[i - 1] = True

    rain_clean_steps = np.zeros(nt, bool)
    if rain is not None and rain.daily_threshold_mm is not None and "precip_mm" in met.columns:
        daily = met["precip_mm"].resample("D").sum()
        wet_days = set(daily.index[daily >= rain.daily_threshold_mm].date)
        for k, ts in enumerate(met.index):
            if ts.hour == 0 and ts.minute == 0 and (ts - pd.Timedelta(days=1)).date() in wet_days:
                rain_clean_steps[k] = True

    A = 0.0
    rho_op = np.empty(nt)
    rho_ref = np.empty(nt)
    events: List[pd.Timestamp] = []
    pending = False
    hours, mins = met.index.hour.to_numpy(), met.index.minute.to_numpy()

    for k in range(nt):
        do_clean = clean_flag[k]
        if pol.kind == "threshold" and pending and hours[k] == pol.clean_hour and mins[k] == 0:
            do_clean, pending = True, False
        if do_clean:
            A *= (1.0 - pol.eta_cl)
            events.append(met.index[k])
        if rain_clean_steps[k]:
            A *= (1.0 - rain.efficiency)
        A += a[k] * p.mu
        rho_op[k] = max(p.rho0 * (1.0 - A * h_t[k]), 0.0)
        rho_ref[k] = max(p.rho0 * (1.0 - A * h_ref), 0.0)
        if pol.kind == "threshold" and rho_ref[k] <= pol.rho_threshold:
            pending = True

    return rho_op, rho_ref, events

def daily_loss_stats(met: pd.DataFrame, p: ConstantMeanParams) -> pd.DataFrame:
    a = pd.Series(_a_series(met["pm"].to_numpy(float), met["tilt_deg"].to_numpy(float)), index=met.index)
    b = p.rho0 * float(incidence_factor_h(p.phi_ref_deg, p.second_surface))
    s1 = a.resample("D").sum()
    s2 = (a ** 2).resample("D").sum()
    df = pd.DataFrame({
        "mean_loss_pp": 100.0 * b * p.mu * s1,
        "sd_loss_pp": 100.0 * p.sigma_dep * b * np.sqrt(s2)
    })
    df["lo95_pp"] = np.maximum(df["mean_loss_pp"] - 1.96 * df["sd_loss_pp"], 0.0)
    df["hi95_pp"] = df["mean_loss_pp"] + 1.96 * df["sd_loss_pp"]
    return df

def field_heat_kw(dni_wm2: np.ndarray, rho: np.ndarray, plant: Plant, idx: pd.DatetimeIndex) -> np.ndarray:
    """Solar field thermal output [A23] Eq. 28-30."""
    eta = plant.eta_opt.reindex(idx).to_numpy(float) if isinstance(plant.eta_opt, pd.Series) else plant.eta_opt
    q_field = dni_wm2 * plant.area_m2 * eta * rho / 1000.0
    q = np.where(q_field <= plant.q_loss_kw, 0.0, q_field - plant.q_loss_kw)
    if plant.q_max_kw is not None:
        q = np.where(q_field > plant.q_max_kw, plant.q_max_kw - plant.q_loss_kw, q)
    return q

def storage_run(q_rec_kw: np.ndarray, demand_kw: np.ndarray, plant: Plant, dt_h: float):
    """Thermal Energy Storage (TES) dispatch model [A23] Eq. 24-26."""
    n = len(q_rec_kw)
    s = plant.s0_kwh
    q_tes, s_hist, wasted = np.zeros(n), np.zeros(n), np.zeros(n)
    for k in range(n):
        if s / dt_h >= plant.s_max_kwh / dt_h:
            q_eff = 0.0
        elif s / dt_h + q_rec_kw[k] > plant.s_max_kwh / dt_h:
            q_eff = (plant.s_max_kwh - s) / dt_h
        else:
            q_eff = q_rec_kw[k]
        wasted[k] = q_rec_kw[k] - q_eff
        avail = s / dt_h + q_eff
        if avail > demand_kw[k]:
            q_tes[k] = demand_kw[k]
        elif avail > 0.0:
            q_tes[k] = avail
        s = s + (q_eff - q_tes[k]) * dt_h
        s_hist[k] = s
    return q_tes, s_hist, wasted

def run_simulation(met: pd.DataFrame, p: ConstantMeanParams, plant: Plant, policy: CleaningPolicy,
                   econ: Economics, rain: Optional[RainRule] = None) -> Results:
    dt_h = _time_step_hours(met.index)
    rho_op, rho_ref, events = simulate_constant_mean(met, p, policy, rain)
    dni = met["dni_Wm2"].to_numpy(float)
    dem = (plant.demand_kw.reindex(met.index).to_numpy(float) if isinstance(plant.demand_kw, pd.Series)
           else np.full(len(met), float(plant.demand_kw)))

    q_s = field_heat_kw(dni, rho_op, plant, met.index)
    q_c = field_heat_kw(dni, np.full(len(met), p.rho0), plant, met.index)
    tes_s, s_s, w_s = storage_run(q_s, dem, plant, dt_h)
    tes_c, s_c, w_c = storage_run(q_c, dem, plant, dt_h)

    ts = pd.DataFrame({
        "rho_op": rho_op,
        "rho_ref15": rho_ref,
        "cleanliness_factor": rho_op / p.rho0,
        "q_field_soiled_kw": q_s,
        "q_field_clean_kw": q_c,
        "q_to_process_soiled_kw": tes_s,
        "q_to_process_clean_kw": tes_c,
        "tes_soc_kwh": s_s,
        "defocus_soiled_kw": w_s,
        "demand_kw": dem
    }, index=met.index)

    e_s = float(tes_s.sum() * dt_h)
    e_c = float(tes_c.sum() * dt_h)
    e_lost = e_c - e_s
    days = len(met) * dt_h / 24.0

    # Economics [A23] Eq. 20-22
    c_cl = ((econ.c_truck / econ.truck_life_years + econ.c_salary + econ.c_maint) * econ.n_crews
            + econ.c_water_fuel_per_m2 * plant.area_m2 * len(events))
    c_deg = econ.heat_value_per_kwh * e_lost
    tcc = c_cl + c_deg

    summ = {
        "Simulated Days": days,
        "Total Cleaning Events": float(len(events)),
        "Heat Delivered - Soiled (kWh_th)": e_s,
        "Heat Delivered - Clean Baseline (kWh_th)": e_c,
        "Thermal Energy Lost to Soiling (kWh_th)": e_lost,
        "Relative Thermal Loss (%)": 100.0 * e_lost / e_c if e_c > 0 else 0.0,
        "Backup Boiler Deficit (kWh_th)": float((dem - tes_s).sum() * dt_h),
        "Mean Cleanliness Factor (-)": float(ts["cleanliness_factor"].mean()),
        "Minimum Reflectance @ 15 deg (-)": float(rho_ref.min()),
        "Annual Cleaning Cost - C_cl (Currency)": c_cl,
        "Soiling Degradation Cost - C_deg (Currency)": c_deg,
        "Total Cost of Cleaning & Soiling - TCC (Currency)": tcc
    }
    if len(events) >= 2:
        gaps = np.diff(pd.DatetimeIndex(events).values).astype("timedelta64[h]").astype(float) / 24.0
        summ["Mean Days Between Cleanings"] = float(gaps.mean())

    dl = daily_loss_stats(met, p)
    return Results(ts=ts, summary=summ, cleaning_events=events, daily_loss=dl)

# ==============================================================================
# 5. SYNTHETIC MENA DEMO GENERATOR (FOR TESTING & DEMONSTRATION)
# ==============================================================================
def generate_mena_demo_data(seed: int = 42, mu: float = 4.5e-6, sigma_dep: float = 1.8e-6,
                            rho0: float = 0.94, dt_h: float = 1.0):
    """Generates realistic MENA desert/industrial weather (including Khamasin dust spikes)."""
    rng = np.random.default_rng(seed)

    def make_mena_pm(idx):
        # Typical MENA background PM10 (~55 ug/m3) + seasonal Khamasin dust storms (250-600 ug/m3)
        base = rng.lognormal(mean=math.log(55.0), sigma=0.45, size=len(idx))
        storms = (rng.random(len(idx)) < 0.025) * rng.uniform(200, 550, len(idx))
        return pd.Series(base + storms, index=idx)

    campaigns = []
    configs = [
        ("Spring_Calibration_0deg", "2026-03-01", 0.0),
        ("Summer_Calibration_30deg", "2026-06-01", 30.0),
        ("Autumn_Validation_15deg", "2026-09-15", 15.0)
    ]
    for name, start, tilt in configs:
        idx = pd.date_range(start, periods=int(10 * 24 / dt_h), freq=f"{int(dt_h * 60)}min")
        pm = make_mena_pm(idx)
        a = _a_series(pm.to_numpy(float), np.full(len(idx), tilt))
        A = np.cumsum(a * (mu + rng.normal(0, sigma_dep, len(idx))))
        times = idx[::12]  # Twice-daily reflectance measurements
        r_true = rho0 * (1 - A[::12] * float(incidence_factor_h(PHI_REF_DEFAULT, True)))
        refl = pd.DataFrame({"r": r_true + rng.normal(0, 0.002, len(times)), "sigma_r": 0.002}, index=times)
        campaigns.append(Campaign(refl=refl, pm=pm, tilt_deg=tilt, name=name))

    idx = pd.date_range("2026-01-01", periods=int(365 * 24 / dt_h), freq=f"{int(dt_h * 60)}min")
    h = idx.hour.to_numpy()
    day = (h >= 6) & (h < 18)
    # Tracking mirrors during day, stowed face-down (180 deg) at night
    tilt = np.where(day, np.abs(65.0 * np.sin(np.pi * (h - 6) / 12.0 - np.pi / 2)), 180.0)
    aoi = np.where(day, 8.0 + 35.0 * np.abs(np.cos(np.pi * (h - 12) / 12.0 * 0.5)), 60.0)
    dni = np.where(day, 880.0 * np.sin(np.pi * (h - 6) / 12.0), 0.0)
    met = pd.DataFrame({
        "pm": make_mena_pm(idx).to_numpy(),
        "tilt_deg": tilt,
        "aoi_deg": aoi,
        "dni_Wm2": dni,
        "precip_mm": 0.0
    }, index=idx)
    return campaigns, met, {"mu": mu, "sigma_dep": sigma_dep}

# ==============================================================================
# 6. ENGINEERING DIAGRAMS (MATPLOTLIB VECTOR ILLUSTRATIONS)
# ==============================================================================
def draw_mirror_physics_diagram():
    """Draws an engineering schematic comparing Second-Surface vs First-Surface Mirrors."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    fig.patch.set_facecolor('white')

    # --- Subplot 1: Second-Surface Mirror ---
    ax = axes[0]
    ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis('off')
    ax.set_title("1. Second-Surface Mirror (Standard CSP Glass)\nOptical Path Amplification: h(φ) = 2 / cos(φ)", fontsize=11, fontweight='bold', color='#1E3A8A')
    # Silver backing
    ax.add_patch(patches.Rectangle((1, 1.2), 8, 0.4, facecolor='#64748B', edgecolor='black'))
    ax.text(5, 1.4, "Reflective Silver Layer (Back)", ha='center', va='center', color='white', fontweight='bold', fontsize=9)
    # Glass layer
    ax.add_patch(patches.Rectangle((1, 1.6), 8, 1.4, facecolor='#BAE6FD', alpha=0.6, edgecolor='#0284C7', lw=1.5))
    ax.text(5, 2.3, "Low-Iron Glass Substrate", ha='center', va='center', color='#0369A1', fontweight='bold', fontsize=9)
    # Dust particles
    for dx in [3.2, 4.8, 6.5]:
        ax.add_patch(patches.Circle((dx, 3.12), 0.14, facecolor='#B45309', edgecolor='#78350F'))
    ax.text(8.5, 3.35, "Dust Layer", color='#B45309', fontweight='bold', fontsize=9)
    # Normal line
    ax.plot([5, 5], [1.6, 5.2], 'k--', lw=1)
    ax.text(5.1, 5.0, "Normal", fontsize=8)
    # Incident & Reflected rays
    ax.annotate("", xy=(5, 1.6), xytext=(2.5, 5.0), arrowprops=dict(arrowstyle="->", color='#DC2626', lw=2.2))
    ax.annotate("", xy=(7.5, 5.0), xytext=(5, 1.6), arrowprops=dict(arrowstyle="->", color='#DC2626', lw=2.2))
    ax.text(2.0, 4.3, "Incident Ray\n(Pass 1 through dust)", color='#DC2626', fontsize=8.5, fontweight='bold')
    ax.text(6.3, 4.3, "Reflected Ray\n(Pass 2 through dust)", color='#DC2626', fontsize=8.5, fontweight='bold')
    ax.text(4.1, 3.8, "φ", fontsize=11, fontweight='bold')

    # --- Subplot 2: First-Surface Mirror ---
    ax = axes[1]
    ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis('off')
    ax.set_title("2. First-Surface Mirror (Front-Coated)\nOptical Path Factor: h(φ) = (1 + sin φ) / cos(φ)", fontsize=11, fontweight='bold', color='#1E3A8A')
    # Substrate
    ax.add_patch(patches.Rectangle((1, 1.2), 8, 1.4, facecolor='#CBD5E1', edgecolor='#475569'))
    ax.text(5, 1.9, "Structural Substrate (Aluminum / Glass)", ha='center', va='center', color='#334155', fontweight='bold', fontsize=9)
    # Front Reflective Layer
    ax.add_patch(patches.Rectangle((1, 2.6), 8, 0.35, facecolor='#38BDF8', edgecolor='#0284C7', lw=1.5))
    ax.text(5, 2.77, "Top Reflective Coating", ha='center', va='center', color='#0F172A', fontweight='bold', fontsize=8.5)
    # Dust particles
    for dx in [3.2, 4.8, 6.5]:
        ax.add_patch(patches.Circle((dx, 3.08), 0.14, facecolor='#B45309', edgecolor='#78350F'))
    ax.plot([5, 5], [2.95, 5.2], 'k--', lw=1)
    ax.annotate("", xy=(5, 2.95), xytext=(2.5, 5.0), arrowprops=dict(arrowstyle="->", color='#16A34A', lw=2.2))
    ax.annotate("", xy=(7.5, 5.0), xytext=(5, 2.95), arrowprops=dict(arrowstyle="->", color='#16A34A', lw=2.2))
    ax.text(2.0, 4.3, "Direct Reflection\nat Top Surface", color='#16A34A', fontsize=8.5, fontweight='bold')
    ax.text(4.1, 3.9, "φ", fontsize=11, fontweight='bold')

    plt.tight_layout()
    return fig

def draw_system_architecture_diagram():
    """Draws the Industrial CSP + TES + Boiler System Integration Flow."""
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.set_xlim(0, 12); ax.set_ylim(0, 4.5); ax.axis('off')
    ax.set_title("Industrial CSP Solar Thermal + TES Integration & Soiling Impact Flow", fontsize=12, fontweight='bold', color='#1E3A8A')

    boxes = [
        (0.3, 1.6, 2.1, 1.5, "#FEF3C7", "#D97706", "1. Solar Field\n(Mirrors & Receiver)\nDNI × Area × η_opt × ρ(t)"),
        (3.2, 1.6, 2.2, 1.5, "#DBEAFE", "#2563EB", "2. Thermal Storage\n(TES Tank)\nCapacity: S_max (kWh)"),
        (6.3, 1.6, 2.3, 1.5, "#DCFCE7", "#16A34A", "3. Industrial Process\n(Factory Heat Load)\nDemand: Q_dem (kW)"),
        (9.5, 1.6, 2.2, 1.5, "#FEE2E2", "#DC2626", "4. Backup Boiler\nCovers Deficit:\nQ_dem - Q_TES"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1", facecolor=fc, edgecolor=ec, lw=2))
        ax.text(x + w/2, y + h/2, txt, ha='center', va='center', fontsize=8.5, fontweight='bold', color='#1E293B')

    # Arrows
    arrow_kw = dict(arrowstyle="->", lw=2, color='#334155')
    ax.annotate("", xy=(3.1, 2.35), xytext=(2.5, 2.35), arrowprops=arrow_kw)
    ax.annotate("", xy=(6.2, 2.35), xytext=(5.5, 2.35), arrowprops=arrow_kw)
    ax.annotate("", xy=(8.7, 2.35), xytext=(9.4, 2.35), arrowprops=dict(arrowstyle="->", lw=2, color='#DC2626'))

    # Dust & Cleaning annotations
    ax.text(1.35, 3.7, "Dust (PM10) reduces ρ(t)\nCleaning restores ρ0", ha='center', va='center',
            fontsize=8, bbox=dict(boxstyle="round", facecolor="#F1F5F9", edgecolor="#94A3B8"))
    ax.annotate("", xy=(1.35, 3.2), xytext=(1.35, 3.45), arrowprops=dict(arrowstyle="->", lw=1.5, color='#64748B'))

    ax.text(4.3, 0.7, "If TES is Full -> Defocusing (Wasted Heat)", ha='center', va='center', fontsize=8, color='#475569', style='italic')
    plt.tight_layout()
    return fig

# ==============================================================================
# 7. EXCEL EXPORT HELPER
# ==============================================================================
def to_excel_bytes(res: Results) -> bytes:
    output = io.BytesIO()
    ts = res.ts.copy()
    if getattr(ts.index, "tz", None) is not None:
        ts.index = ts.index.tz_localize(None)
    dl = res.daily_loss.copy()
    if getattr(dl.index, "tz", None) is not None:
        dl.index = dl.index.tz_localize(None)
    summ_df = pd.DataFrame({"Metric": list(res.summary.keys()), "Value": list(res.summary.values())})

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        summ_df.to_excel(writer, sheet_name="Executive_Summary", index=False)
        ts.to_excel(writer, sheet_name="Hourly_Timeseries")
        dl.to_excel(writer, sheet_name="Daily_Soiling_Loss")
    return output.getvalue()

# ==============================================================================
# 8. STREAMLIT USER INTERFACE (5 COMPREHENSIVE TABS)
# ==============================================================================
st.markdown('<div class="main-header">☀️ CSP Mirror Soiling, TES & Cleaning Optimizer</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Industrial Solar Thermal Decision-Support Tool for Egypt & the MENA Region | Based on Picotti et al. (2023) & Anderson et al. (2023)</div>', unsafe_allow_html=True)

# Initialize session state
if "cal_params" not in st.session_state:
    st.session_state["cal_params"] = None
if "sim_results" not in st.session_state:
    st.session_state["sim_results"] = None

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📘 1. Guide & Architecture",
    "🎯 2. Site Calibration",
    "🏭 3. Plant Simulation & Economics",
    "📐 4. Equations & Nomenclature",
    "⚠️ 5. MENA Technical Notes"
])

# ------------------------------------------------------------------------------
# TAB 1: OVERVIEW, ARCHITECTURE & VISUAL DIAGRAMS
# ------------------------------------------------------------------------------
with tab1:
    st.header("How This Tool Works & What It Calculates")
    st.write("""
    This application helps factory owners, energy managers, and CSP engineers in **Egypt and the MENA region** quantify how airborne dust (**soiling**) degrades solar mirror reflectance, reduces thermal energy delivery to industrial processes, increases backup boiler fuel consumption, and determines the **economically optimal mirror cleaning schedule**.
    """)

    st.pyplot(draw_system_architecture_diagram())

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        ### 📥 What You Need to Input
        1. **Step 1 — Site Calibration (Short Field Campaign ~7–14 days):**
           * **Reflectance CSV:** Periodic measurements using a portable reflectometer (e.g., D&S at 15° incidence) on uncleaned sample mirrors.
           * **Dust Concentration CSV:** Hourly ambient dust data ($\text{PM}_{10}$ or $\text{TSP}$ in $\mu\text{g/m}^3$) from a local station or CAMS reanalysis.
        2. **Step 2 — Full-Year Plant Operation (8,760 hours):**
           * **Meteorological & Tracking CSV:** Hourly `pm`, mirror `tilt_deg`, solar angle of incidence `aoi_deg`, and Direct Normal Irradiance `dni_Wm2` ($W/m^2$).
           * **Plant & TES Specs:** Mirror aperture area ($m^2$), optical efficiency ($\eta_{\text{opt}}$), thermal losses, process heat demand ($kW_{\text{th}}$), and storage tank capacity ($kWh_{\text{th}}$).
           * **Cleaning & Fuel Economics:** Local cost of displaced boiler fuel (e.g., Natural Gas/Mazut per $kWh_{\text{th}}$) and cleaning crew/water/equipment costs.
        """)
    with col2:
        st.markdown("""
        ### 📤 What the Tool Delivers
        * **Local Deposition Rate ($\tilde{\mu}$):** A site-specific parameter calibrated to your factory's exact dust characteristics.
        * **Hourly Reflectance Profile ($\rho(t)$):** Tracks cleanliness degradation and recovery after each washing event.
        * **Thermal Energy Deficit ($kWh_{\text{th}}$):** Exact heat lost due to dust and the extra load placed on your backup fossil-fuel boiler.
        * **Total Cost of Cleaning & Soiling ($\text{TCC}$):** Balances washing expenses ($C_{\text{cl}}$) against lost solar heat value ($C_{\text{deg}}$) so you can find the minimum-cost cleaning threshold.
        * **Downloadable Excel Report:** Complete executive summary and hourly time-series logs.
        """)

    st.divider()
    st.subheader("🔬 Optical Physics: First-Surface vs. Second-Surface Mirrors")
    st.write("Most commercial parabolic troughs (PTC) and heliostats in MENA use **Second-Surface Glass Mirrors**, where sunlight passes through the dust layer **twice** (entering and exiting the glass), amplifying optical losses at high incidence angles:")
    st.pyplot(draw_mirror_physics_diagram())

# ------------------------------------------------------------------------------
# TAB 2: CALIBRATION & VALIDATION
# ------------------------------------------------------------------------------
with tab2:
    st.header("Step 1: Local Site Soiling Calibration")
    st.markdown('<div class="info-box">Because dust composition varies dramatically between Cairo, Upper Egypt, the Gulf, and North Africa, this model calibrates a local deposition rate (<b>μ̃</b>) directly from short-term field measurements at your site.</div>', unsafe_allow_html=True)
    st.write("")

    data_source = st.radio("Select Calibration Data Source:", ["Use Built-in MENA Demo Data (Includes Khamasin Dust Spikes)", "Upload Field Measurement CSVs"], horizontal=True)

    c1, c2, c3, c4 = st.columns(4)
    rho0_in = c1.number_input("Clean Mirror Reflectance (ρ₀)", value=0.94, min_value=0.50, max_value=1.00, step=0.01)
    phi_ref_in = c2.number_input("Reflectometer Angle φ_ref (°)", value=15.0, min_value=1.0, max_value=80.0, step=1.0)
    mirror_type = c3.selectbox("Mirror Construction", ["Second-Surface (Glass)", "First-Surface (Front-Coated)"])
    pm_label_in = c4.text_input("Dust Metric Label", value="PM10")
    is_second = mirror_type.startswith("Second")

    if data_source.startswith("Upload"):
        u1, u2 = st.columns(2)
        refl_file = u1.file_uploader("Upload Reflectance CSV (columns: campaign, mirror, time, r, sigma_r, tilt_deg)", type=["csv"])
        env_file = u2.file_uploader("Upload Ambient Dust CSV (columns: time, pm in µg/m³)", type=["csv"])

    if st.button("▶ Run Local Calibration", type="primary"):
        try:
            if data_source.startswith("Use Built-in"):
                camps, met_demo, truth = generate_mena_demo_data(rho0=rho0_in)
                st.session_state["demo_met"] = met_demo
                fit_camps = camps[:2]
                val_camps = camps[2:]
            else:
                if not refl_file or not env_file:
                    st.error("Please upload both Reflectance CSV and Dust CSV files.")
                    st.stop()
                refl_df = pd.read_csv(refl_file, parse_dates=["time"])
                env_df = pd.read_csv(env_file, parse_dates=["time"], index_col="time")
                camps = []
                for (cname, mirror), g in refl_df.groupby(["campaign", "mirror"]):
                    g = g.sort_values("time").set_index("time")
                    keep = ["r", "sigma_r"] + (["use"] if "use" in g.columns else [])
                    pm_sub = env_df["pm"][(env_df.index >= g.index.min()) & (env_df.index <= g.index.max())]
                    camps.append(Campaign(refl=g[keep], pm=pm_sub, tilt_deg=float(g["tilt_deg"].iloc[0]), name=f"{cname}/{mirror}"))
                fit_camps = camps[:-1] if len(camps) > 1 else camps
                val_camps = camps[-1:] if len(camps) > 1 else []

            params = fit_constant_mean(fit_camps, rho0=rho0_in, phi_ref_deg=phi_ref_in, second_surface=is_second, pm_label=pm_label_in)
            st.session_state["cal_params"] = params

            st.success("✅ Calibration Completed Successfully!")
            m1, m2, m3 = st.columns(3)
            m1.metric("Calibrated Deposition Rate (μ̃)", f"{params.mu:.3e} / step")
            m2.metric("Time Step (Δt)", f"{params.dt_hours:.1f} hours")
            if val_camps:
                val_df = predict_campaign(val_camps[0], params)
                rmse_val = val_df["rmse_pp"].iloc[0]
                m3.metric("Validation Error (RMSE)", f"{rmse_val:.2f} percentage pts")

            with st.expander("🔍 View Statistical Uncertainty & Validation Details (For Technical Review)"):
                st.write(f"- **Deposition Uncertainty ($\sigma_{{dep}}$):** `{params.sigma_dep:.3e}` per step")
                if params.mu_ci:
                    st.write(f"- **95% Confidence Interval for $\tilde{{\mu}}$:** `[{params.mu_ci[0]:.3e}, {params.mu_ci[1]:.3e}]`")
                if val_camps:
                    fig_v, ax_v = plt.subplots(figsize=(8, 3))
                    ax_v.plot(val_df.index, val_df["r_meas"], "o", label="Measured Reflectance", color="#1E3A8A")
                    ax_v.plot(val_df.index, val_df["r_pred"], "-", label="Model Prediction", color="#DC2626", lw=2)
                    ax_v.set_title(f"Independent Validation: {val_camps[0].name} (RMSE = {rmse_val:.2f} pp)")
                    ax_v.set_ylabel("Reflectance (-)")
                    ax_v.legend(); ax_v.grid(True, alpha=0.3)
                    st.pyplot(fig_v)

        except Exception as e:
            st.error(f"Calibration Error: {e}")

# ------------------------------------------------------------------------------
# TAB 3: FULL PLANT SIMULATION, ECONOMICS & EXPORT
# ------------------------------------------------------------------------------
with tab3:
    st.header("Step 2: Full-Year Plant Simulation & Cleaning Optimization")

    use_manual = st.checkbox("Enter pre-calibrated μ̃ manually (skip Step 1)", value=False)
    if use_manual:
        mc1, mc2, mc3, mc4 = st.columns(4)
        mu_man = mc1.number_input("μ̃ (per step)", value=4.5e-6, format="%.2e")
        sig_man = mc2.number_input("σ_dep (per step)", value=1.8e-6, format="%.2e")
        dt_man = mc3.number_input("Time Step Δt (h)", value=1.0)
        rho0_man = mc4.number_input("Clean Reflectance ρ₀", value=0.94)
        active_params = ConstantMeanParams(mu=mu_man, sigma_dep=sig_man, dt_hours=dt_man, rho0=rho0_man, second_surface=is_second)
    else:
        active_params = st.session_state.get("cal_params")
        if active_params is None:
            st.warning("⚠️ Please run calibration in Tab 2 first, or check 'Enter pre-calibrated μ̃ manually' above.")

    op_source = st.radio("Operation Weather & Tracking Data:", ["Use Built-in MENA Annual Dataset (8,760 hrs)", "Upload Annual Operation CSV"], horizontal=True)
    if op_source.startswith("Upload"):
        op_file = st.file_uploader("Upload Annual Operation CSV (columns: time, pm, tilt_deg, aoi_deg, dni_Wm2 [, precip_mm])", type=["csv"])

    st.subheader("1. Solar Field & Thermal Energy Storage (TES) Parameters")
    p1, p2, p3, p4, p5, p6 = st.columns(6)
    area_in = p1.number_input("Mirror Area (m²)", value=5000.0, step=500.0)
    eta_in = p2.number_input("Optical Eff. η_opt (-)", value=0.72, min_value=0.1, max_value=1.0, step=0.01, help="Excluding mirror reflectance!")
    qloss_in = p3.number_input("Thermal Loss Q_loss (kW)", value=50.0, step=10.0)
    dem_in = p4.number_input("Factory Heat Load (kW)", value=800.0, step=50.0)
    smax_in = p5.number_input("TES Capacity (kWh_th)", value=6000.0, step=500.0)
    qmax_in = p6.number_input("Max Receiver Power (kW)", value=0.0, step=100.0, help="0 = No upper limit")

    st.subheader("2. Cleaning Policy & Local Economics (Enter in Local Currency, e.g., EGP or USD)")
    e1, e2, e3, e4 = st.columns(4)
    pol_type = e1.selectbox("Cleaning Strategy", ["Reflectance Threshold", "Fixed Annual Frequency"])
    if pol_type == "Reflectance Threshold":
        thr_in = e2.number_input("Trigger Reflectance Threshold", value=0.82, min_value=0.50, max_value=0.95, step=0.01)
        nclean_in = 12
    else:
        nclean_in = e2.number_input("Cleanings per Year", value=24, min_value=1, max_value=365)
        thr_in = 0.80
    eta_cl_in = e3.number_input("Washing Efficiency η_cl", value=0.99, min_value=0.5, max_value=1.0, step=0.01)
    heat_val_in = e4.number_input("Displaced Fuel Heat Value (/kWh_th)", value=0.04, format="%.4f", help="Cost of producing 1 kWh_th via backup gas/mazut boiler")

    c_e1, c_e2, c_e3, c_e4 = st.columns(4)
    c_wf_in = c_e1.number_input("Water + Fuel Cost (/m²/wash)", value=0.02, format="%.4f")
    c_sal_in = c_e2.number_input("Annual Crew Salaries", value=6000.0, step=500.0)
    c_truck_in = c_e3.number_input("Cleaning Truck/Equipment CAPEX", value=25000.0, step=1000.0)
    c_maint_in = c_e4.number_input("Annual Equipment Maintenance", value=1500.0, step=250.0)

    with st.expander("🌧️ Optional: MENA Rain Washing Sensitivity Rule"):
        rain_active = st.checkbox("Enable Rain Cleaning Rule (Not scientifically standardized; use for sensitivity analysis only)")
        r1, r2 = st.columns(2)
        rain_thr_in = r1.number_input("Daily Rain Threshold (mm/day)", value=10.8, help="10.8 mm reference from El Boujdaini et al. (2022) in Morocco")
        rain_eff_in = r2.number_input("Dust Removed by Rain (0 to 1)", value=0.50, min_value=0.0, max_value=1.0)

    if st.button("🚀 Run Full-Year Plant Simulation", type="primary"):
        if active_params is None:
            st.error("Cannot run simulation without calibration parameters.")
            st.stop()
        try:
            if op_source.startswith("Use Built-in"):
                if "demo_met" not in st.session_state:
                    _, st.session_state["demo_met"], _ = generate_mena_demo_data(rho0=active_params.rho0)
                met_df = st.session_state["demo_met"].copy()
            else:
                if not op_file:
                    st.error("Please upload the Annual Operation CSV file.")
                    st.stop()
                met_df = pd.read_csv(op_file, parse_dates=["time"], index_col="time")

            plant_obj = Plant(
                area_m2=area_in, eta_opt=eta_in, q_loss_kw=qloss_in, demand_kw=dem_in,
                s_max_kwh=smax_in, q_max_kw=(qmax_in if qmax_in > 0 else None)
            )
            pol_obj = CleaningPolicy(
                kind=("threshold" if pol_type == "Reflectance Threshold" else "fixed"),
                rho_threshold=thr_in, cleans_per_year=nclean_in, eta_cl=eta_cl_in
            )
            econ_obj = Economics(
                heat_value_per_kwh=heat_val_in, c_truck=c_truck_in, c_salary=c_sal_in,
                c_maint=c_maint_in, c_water_fuel_per_m2=c_wf_in
            )
            rain_obj = RainRule(daily_threshold_mm=rain_thr_in, efficiency=rain_eff_in) if rain_active else None

            res = run_simulation(met_df, active_params, plant_obj, pol_obj, econ_obj, rain_obj)
            st.session_state["sim_results"] = res

            st.success("✅ Annual Simulation Completed!")

            # Executive KPI Cards
            s = res.summary
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total Cost (TCC)", f"{s['Total Cost of Cleaning & Soiling - TCC (Currency)']:,.2f}", help="Cleaning Cost + Lost Heat Cost")
            k2.metric("Cleaning Events / Year", f"{int(s['Total Cleaning Events'])} washes")
            k3.metric("Thermal Loss Due to Dust", f"{s['Relative Thermal Loss (%)']:.2f} %", f"-{s['Thermal Energy Lost to Soiling (kWh_th)']:,.0f} kWh")
            k4.metric("Mean Cleanliness Factor", f"{s['Mean Cleanliness Factor (-)']:.3f}")

            # Summary Table & Excel Export
            col_tbl, col_dl = st.columns([2, 1])
            with col_tbl:
                st.subheader("📊 Executive Summary Table")
                sum_df = pd.DataFrame({"Metric": list(s.keys()), "Value": [f"{v:,.3f}" for v in s.values()]})
                st.dataframe(sum_df, use_container_width=True, hide_index=True)

            with col_dl:
                st.subheader("💾 Export Full Report")
                st.write("Download all hourly profiles, daily loss distributions, and executive KPIs in a multi-sheet Excel workbook:")
                excel_data = to_excel_bytes(res)
                st.download_button(
                    label="📥 Download Excel Report (.xlsx)",
                    data=excel_data,
                    file_name=f"CSP_MENA_Soiling_Report_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    type="primary"
                )

            # Interactive Charts
            st.subheader("📈 Visual Performance & Storage Analytics")
            ts = res.ts
            fig, ax = plt.subplots(4, 1, figsize=(11, 13), sharex=True)

            # Plot 1: Reflectance & Cleanings
            ax[0].plot(ts.index, ts["rho_ref15"], color="#1E3A8A", lw=1.2, label="Reflectance @ 15° (ρ_ref)")
            if pol_obj.kind == "threshold":
                ax[0].axhline(pol_obj.rho_threshold, color="#DC2626", ls="--", lw=1.2, label=f"Cleaning Trigger ({pol_obj.rho_threshold})")
            for ev in res.cleaning_events:
                ax[0].axvline(ev, color="#16A34A", alpha=0.35, lw=1.0)
            ax[0].set_ylabel("Reflectance (-)")
            ax[0].set_title("Mirror Reflectance Trajectory (Green Vertical Lines = Washing Events)", fontweight="bold")
            ax[0].legend(loc="lower left"); ax[0].grid(True, alpha=0.25)

            # Plot 2: Daily Soiling Loss Rate
            dl = res.daily_loss
            ax[1].fill_between(dl.index, dl["lo95_pp"], dl["hi95_pp"], color="#F59E0B", alpha=0.25, label="95% Confidence Band (±1.96σ)")
            ax[1].plot(dl.index, dl["mean_loss_pp"], color="#D97706", lw=1.0, label="Expected Daily Reflectance Drop")
            ax[1].set_ylabel("Loss (pp / day)")
            ax[1].set_title("Daily Uncleaned Soiling Rate (Highlighting Dust Storm Spikes)", fontweight="bold")
            ax[1].legend(loc="upper right"); ax[1].grid(True, alpha=0.25)

            # Plot 3: Daily Average Thermal Delivery
            dd = ts[["q_to_process_clean_kw", "q_to_process_soiled_kw"]].resample("D").mean()
            ax[2].plot(dd.index, dd["q_to_process_clean_kw"], color="#0284C7", lw=1.3, label="Clean Mirror Baseline (kW)")
            ax[2].plot(dd.index, dd["q_to_process_soiled_kw"], color="#EA580C", lw=1.3, label="Actual Soiled Operation (kW)")
            ax[2].set_ylabel("Thermal Power (kW)")
            ax[2].set_title("Daily Average Solar Heat Delivered to Factory Process", fontweight="bold")
            ax[2].legend(loc="lower left"); ax[2].grid(True, alpha=0.25)

            # Plot 4: TES State of Charge
            ax[3].plot(ts.index, ts["tes_soc_kwh"], color="#7C3AED", lw=0.9, label="TES Stored Thermal Energy (kWh)")
            ax[3].set_ylabel("TES Energy (kWh)")
            ax[3].set_title("Thermal Energy Storage (TES) Charge/Discharge Dynamics", fontweight="bold")
            ax[3].legend(loc="upper right"); ax[3].grid(True, alpha=0.25)

            plt.tight_layout()
            st.pyplot(fig)

        except Exception as e:
            st.error(f"Simulation Error: {e}")

# ------------------------------------------------------------------------------
# TAB 4: MATHEMATICAL APPENDIX, EQUATIONS & NOMENCLATURE
# ------------------------------------------------------------------------------
with tab4:
    st.header("📐 Mathematical Appendix, Equations & Constants")
    st.write("Complete transparency of every equation, constant, and assumption implemented in the calculation engine.")

    st.subheader("1. Governing Equations Table")
    eq_data = [
        {
            "Module": "Dust Deposition",
            "Equation": "ΔA_k = PM_k · cos(θ_k) · μ̃",
            "Description": "Incremental fractional mirror area covered by dust per time step Δt. Clipped at 0 if mirror is stowed face-down (θ > 90°).",
            "Source": "Picotti et al. (2023) [P23], Eq. 17 & 30"
        },
        {
            "Module": "Optical Path Factor",
            "Equation": "h(φ) = 2 / cos(φ)  [2nd-surface]\nh(φ) = (1 + sin φ) / cos(φ)  [1st-surface]",
            "Description": "Accounts for light passing twice through the dust layer at solar angle of incidence φ.",
            "Source": "Picotti et al. (2023) [P23], Eq. 5"
        },
        {
            "Module": "Mirror Reflectance",
            "Equation": "ρ(t) = ρ₀ · (1 - A(t) · h(φ(t)))",
            "Description": "Instantaneous specular reflectance based on clean reflectance ρ₀ and accumulated dust area A(t).",
            "Source": "Picotti et al. (2023) [P23], Eq. 1"
        },
        {
            "Module": "MLE Calibration",
            "Equation": "NLL = Σ [0.5·ln(2π·Var) + (Δr - Mean)² / (2·Var)]",
            "Description": "Maximum Likelihood Estimation fitting local μ̃ and σ_dep against consecutive reflectometer readings.",
            "Source": "Picotti et al. (2023) [P23], Eq. 22, 23, 27"
        },
        {
            "Module": "Cleaning Restoration",
            "Equation": "A_after = A_before · (1 - η_cl)",
            "Description": "Fractional dust removal upon washing event (typically at midnight to avoid daytime downtime).",
            "Source": "Anderson et al. (2023) [A23], Eq. 31"
        },
        {
            "Module": "Solar Field Heat",
            "Equation": "Q_field = (DNI · Area · η_opt · ρ_op / 1000) - Q_loss",
            "Description": "Net thermal power delivered by the solar field after optical and receiver/piping losses.",
            "Source": "Anderson et al. (2023) [A23], Eq. 28–30"
        },
        {
            "Module": "TES Energy Balance",
            "Equation": "S_k = S_{k-1} + (Q_eff - Q_TES) · Δt",
            "Description": "Hourly energy balance of the Thermal Energy Storage tank bounded by [0, S_max].",
            "Source": "Anderson et al. (2023) [A23], Eq. 24–26"
        },
        {
            "Module": "Total Cost (TCC)",
            "Equation": "TCC = C_cl + C_deg = [Annual Fixed + Water/Fuel·Area·N_wash] + [Val_heat · E_lost]",
            "Description": "Total annual economic impact combining washing expenses and lost solar thermal energy.",
            "Source": "Anderson et al. (2023) [A23], Eq. 20–22"
        }
    ]
    st.table(pd.DataFrame(eq_data))

    st.subheader("2. Default Constants & Engineering Justification")
    const_data = [
        {"Constant": "φ_ref = 15.0°", "Meaning": "Reference Reflectometer Angle", "Origin & Validity": "Standard measurement incidence angle of Devices & Services (D&S) portable specular reflectometers [P23]."},
        {"Constant": "φ_min = 1.0°", "Meaning": "Minimum Valid Incidence Angle", "Origin & Validity": "Lower validity limit of Eq. 5 in [P23] to avoid near-zero cosine edge artifacts."},
        {"Constant": "η_cl = 0.99", "Meaning": "Cleaning Efficiency (99%)", "Origin & Validity": "Empirical efficiency for high-pressure water + mechanical brush washing [A23, Table 3]."},
        {"Constant": "Rain = 10.8 mm", "Meaning": "Optional Rain Cleaning Threshold", "Origin & Validity": "Empirical daily rainfall threshold observed in Morocco (El Boujdaini et al., 2022). Optional sensitivity parameter only."}
    ]
    st.table(pd.DataFrame(const_data))

    st.subheader("3. Nomenclature & Units")
    nom_data = [
        {"Symbol": "μ̃", "Unit": "m² / (μg/m³ · step)", "Definition": "Effective site-specific dust deposition rate per time step Δt"},
        {"Symbol": "σ_dep", "Unit": "m² / (μg/m³ · step)", "Definition": "Standard deviation capturing stochastic variability in dust deposition"},
        {"Symbol": "ρ₀", "Unit": "Dimensionless (-)", "Definition": "Clean mirror specular reflectance (typically 0.92 – 0.95 for solar glass)"},
        {"Symbol": "ρ_op", "Unit": "Dimensionless (-)", "Definition": "Operational reflectance at actual solar Angle of Incidence (AOI)"},
        {"Symbol": "ρ_ref15", "Unit": "Dimensionless (-)", "Definition": "Reference reflectance normalized to 15° (used to trigger cleaning)"},
        {"Symbol": "η_opt", "Unit": "Dimensionless (-)", "Definition": "Collector optical efficiency EXCLUDING mirror reflectance (τ · α · γ · IAM · cos)"},
        {"Symbol": "DNI", "Unit": "W/m²", "Definition": "Direct Normal Irradiance"},
        {"Symbol": "PM", "Unit": "μg/m³", "Definition": "Ambient particulate matter concentration (PM10 or TSP; must match calibration)"},
        {"Symbol": "TCC", "Unit": "Local Currency / yr", "Definition": "Total Cost of Cleaning (C_cl) + Thermal Degradation Cost (C_deg)"}
    ]
    st.table(pd.DataFrame(nom_data))

# ------------------------------------------------------------------------------
# TAB 5: TECHNICAL NOTES & MENA SPECIFIC LIMITATIONS
# ------------------------------------------------------------------------------
with tab5:
    st.header("⚠️ Scientific Scope & MENA-Specific Engineering Notes")
    st.markdown("""
    To ensure engineering rigor when deploying this tool for feasibility studies or plant operations in **Egypt and the MENA region**, please observe the following technical boundaries:

    1. **Local Calibration is Mandatory (Do Not Transfer Australian/European Constants):**
       * [P23] was originally validated on heliostat fields in Australia. Dust particle size distributions and mineral compositions in Egypt (e.g., quartz/calcite desert dust vs. industrial cement/steel zones) differ significantly. Always run a **7–14 day local calibration campaign** at your factory site to estimate $\tilde{\mu}$.
    2. **Parabolic Trough (PTC) vs. Heliostat Geometry:**
       * The optical path factor $h(\phi) = 2/\cos(\phi)$ applies universally to second-surface mirrors. However, for **PTC collectors**, ensure `eta_opt` already accounts for the **Incidence Angle Modifier (IAM)** and **end-losses**, and do **not** include clean mirror reflectance ($\rho_0$) inside `eta_opt` (otherwise reflectance will be double-counted).
    3. **Khamasin Dust Storms & Horizontal Deposition:**
       * During severe MENA dust storms (e.g., *Khamasin* winds), high wind speeds can cause horizontal impaction on nearly vertical mirrors ($\theta \approx 90^\circ$), which pure gravitational $\cos(\theta)$ models may slightly underestimate.
    4. **Coastal & Nile Delta Humidity / Dew Cementation:**
       * Relative humidity (RH) and morning dew are not explicitly modeled in the simplified `ConstantMean` framework. In humid industrial zones (e.g., Alexandria, Damietta, Suez, or Delta regions), morning dew can cause **dust cementation**, lowering $\eta_{\text{cl}}$ below 0.99 and requiring brush-assisted washing rather than water-only spraying.
    5. **Unit Consistency (CAMS Reanalysis Users):**
       * If downloading atmospheric data from **Copernicus CAMS**, note that CAMS provides particulate matter in $\text{kg/m}^3$ (multiply by **$10^9$** to convert to $\mu\text{g/m}^3$) and irradiation in $\text{Wh/m}^2$ per step (divide by $\Delta t$ in hours to get $\text{W/m}^2$).
    """)