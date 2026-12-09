"""Core Supply Chain & Logistics Analytics Engine."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def prepare_shipment_df(df: pd.DataFrame) -> pd.DataFrame:
    """Enrich shipment DataFrame with derived logistics metrics."""
    out = df.copy()
    if "Rute" not in out.columns and {"Asal", "Tujuan"}.issubset(out.columns):
        out["Rute"] = out["Asal"].astype(str) + " -> " + out["Tujuan"].astype(str)

    if {"Actual_Lead_Time_Hari", "Target_Lead_Time_Hari"}.issubset(out.columns):
        out["Selisih_Lead_Time"] = out["Actual_Lead_Time_Hari"] - out["Target_Lead_Time_Hari"]
        out["Tepat_Waktu"] = out["Selisih_Lead_Time"] <= 0
        out["Status_Pengiriman"] = np.where(out["Tepat_Waktu"], "Tepat Waktu", "Terlambat")

    if {"Biaya_Kirim_IDR", "Berat_Kg"}.issubset(out.columns):
        safe_weight = out["Berat_Kg"].replace(0, np.nan)
        out["Biaya_Per_Kg"] = (out["Biaya_Kirim_IDR"] / safe_weight).round(2)

    return out


def compute_shipment_kpis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute headline logistics KPIs."""
    enriched = prepare_shipment_df(df)
    total_shipments = len(enriched)

    otd_rate = float(enriched["Tepat_Waktu"].mean() * 100) if "Tepat_Waktu" in enriched.columns and total_shipments > 0 else 0.0
    avg_lead_time = float(enriched["Actual_Lead_Time_Hari"].mean()) if "Actual_Lead_Time_Hari" in enriched.columns and total_shipments > 0 else 0.0

    late_df = enriched[enriched["Selisih_Lead_Time"] > 0] if "Selisih_Lead_Time" in enriched.columns else pd.DataFrame()
    avg_delay = float(late_df["Selisih_Lead_Time"].mean()) if len(late_df) > 0 else 0.0

    total_cost = float(enriched["Biaya_Kirim_IDR"].sum()) if "Biaya_Kirim_IDR" in enriched.columns else 0.0
    total_weight = float(enriched["Berat_Kg"].sum()) if "Berat_Kg" in enriched.columns else 0.0
    avg_cost_per_kg = (total_cost / total_weight) if total_weight > 0 else 0.0

    damage_rate = 0.0
    if "Kondisi_Barang" in enriched.columns and total_shipments > 0:
        damage_rate = float((enriched["Kondisi_Barang"] != "Baik").mean() * 100)

    return {
        "total_shipments": total_shipments,
        "otd_rate_pct": round(otd_rate, 2),
        "avg_lead_time_days": round(avg_lead_time, 2),
        "avg_delay_days_when_late": round(avg_delay, 2),
        "total_cost_idr": round(total_cost, 0),
        "total_weight_kg": round(total_weight, 2),
        "avg_cost_per_kg_idr": round(avg_cost_per_kg, 2),
        "damage_rate_pct": round(damage_rate, 2),
    }


def analyze_routes(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate shipment performance by route."""
    enriched = prepare_shipment_df(df)
    if "Rute" not in enriched.columns:
        return pd.DataFrame()

    agg_dict: dict[str, tuple[str, Any]] = {
        "Jumlah_Pengiriman": ("ID_Pengiriman", "count") if "ID_Pengiriman" in enriched.columns else ("Rute", "count"),
    }
    if "Actual_Lead_Time_Hari" in enriched.columns:
        agg_dict["Rata2_Lead_Time_Hari"] = ("Actual_Lead_Time_Hari", "mean")
    if "Tepat_Waktu" in enriched.columns:
        agg_dict["OTD_Persen"] = ("Tepat_Waktu", lambda s: s.mean() * 100)
    if "Biaya_Kirim_IDR" in enriched.columns:
        agg_dict["Total_Biaya_IDR"] = ("Biaya_Kirim_IDR", "sum")
        agg_dict["Rata2_Biaya_IDR"] = ("Biaya_Kirim_IDR", "mean")
    if "Biaya_Per_Kg" in enriched.columns:
        agg_dict["Rata2_Biaya_Per_Kg"] = ("Biaya_Per_Kg", "mean")
    if "Berat_Kg" in enriched.columns:
        agg_dict["Total_Berat_Kg"] = ("Berat_Kg", "sum")

    res = enriched.groupby("Rute", observed=True).agg(**agg_dict).reset_index()
    for col in res.columns:
        if col != "Rute" and pd.api.types.is_float_dtype(res[col]):
            res[col] = res[col].round(2)
    return res.sort_values("Jumlah_Pengiriman", ascending=False).reset_index(drop=True)


def analyze_carriers(df: pd.DataFrame) -> pd.DataFrame:
    """Score and compare carrier/vendor performance."""
    enriched = prepare_shipment_df(df)
    if "Kurir" not in enriched.columns:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for kurir, grp in enriched.groupby("Kurir", observed=True):
        n = len(grp)
        otd = float(grp["Tepat_Waktu"].mean() * 100) if "Tepat_Waktu" in grp.columns else 0.0
        avg_lt = float(grp["Actual_Lead_Time_Hari"].mean()) if "Actual_Lead_Time_Hari" in grp.columns else 0.0
        avg_cost_kg = float(grp["Biaya_Per_Kg"].mean()) if "Biaya_Per_Kg" in grp.columns else 0.0
        dmg = float((grp["Kondisi_Barang"] != "Baik").mean() * 100) if "Kondisi_Barang" in grp.columns else 0.0

        rows.append(
            {
                "Kurir": kurir,
                "Total_Pengiriman": n,
                "OTD_Persen": round(otd, 2),
                "Rata2_Lead_Time_Hari": round(avg_lt, 2),
                "Rata2_Biaya_Per_Kg": round(avg_cost_kg, 2),
                "Tingkat_Kendala_Persen": round(dmg, 2),
            }
        )

    res = pd.DataFrame(rows)
    if len(res) > 0:
        max_cost = res["Rata2_Biaya_Per_Kg"].max() or 1.0
        cost_score = 100.0 * (1.0 - (res["Rata2_Biaya_Per_Kg"] / (max_cost * 1.25)))
        quality_score = 100.0 - (res["Tingkat_Kendala_Persen"] * 5.0).clip(upper=100.0)
        res["Skor_Performa"] = (0.50 * res["OTD_Persen"] + 0.30 * quality_score + 0.20 * cost_score).round(1)
        res = res.sort_values("Skor_Performa", ascending=False).reset_index(drop=True)
    return res


def detect_cost_and_delay_anomalies(df: pd.DataFrame, z_threshold: float = 2.5) -> pd.DataFrame:
    """Detect abnormal shipping costs per kg or severe delivery delays using Z-scores."""
    enriched = prepare_shipment_df(df)
    flags = pd.Series(False, index=enriched.index)
    reasons = pd.Series("", index=enriched.index)

    if "Biaya_Per_Kg" in enriched.columns and enriched["Biaya_Per_Kg"].std(ddof=1) > 0:
        z_cost = np.abs(stats.zscore(enriched["Biaya_Per_Kg"].fillna(enriched["Biaya_Per_Kg"].median())))
        cost_anom = z_cost > z_threshold
        flags = flags | cost_anom
        reasons = np.where(cost_anom, reasons + "Biaya/kg tidak wajar; ", reasons)

    if "Selisih_Lead_Time" in enriched.columns and enriched["Selisih_Lead_Time"].std(ddof=1) > 0:
        z_delay = stats.zscore(enriched["Selisih_Lead_Time"].fillna(0))
        delay_anom = z_delay > z_threshold
        flags = flags | delay_anom
        reasons = np.where(delay_anom, reasons + "Keterlambatan ekstrem; ", reasons)

    anomalies = enriched[flags].copy()
    anomalies["Alasan_Anomali"] = pd.Series(reasons, index=enriched.index)[flags].str.rstrip("; ")
    return anomalies.reset_index(drop=True)


def analyze_inventory(df: pd.DataFrame, service_level_z: float = 1.65) -> pd.DataFrame:
    """Compute Safety Stock, Reorder Point (ROP), Days of Supply, and ABC class."""
    out = df.copy()
    demand = out["Permintaan_Harian_Rata2"].astype(float)
    lt = out["Lead_Time_Supplier_Hari"].astype(float)
    std_d = out["Std_Permintaan_Harian"].astype(float) if "Std_Permintaan_Harian" in out.columns else demand * 0.25

    out["Safety_Stock"] = np.ceil(service_level_z * std_d * np.sqrt(lt)).astype(int)
    out["Reorder_Point_ROP"] = np.ceil(demand * lt + out["Safety_Stock"]).astype(int)
    out["Days_Of_Supply"] = (out["Stok_Saat_Ini"] / demand.replace(0, np.nan)).round(1)
    out["Nilai_Stok_IDR"] = (out["Stok_Saat_Ini"] * out["Harga_Unit_IDR"]).round(0)
    out["Nilai_Permintaan_Tahunan_IDR"] = (demand * 365 * out["Harga_Unit_IDR"]).round(0)

    out["Status_Stok"] = np.where(
        out["Stok_Saat_Ini"] <= out["Safety_Stock"],
        "Kritis (Di Bawah Safety Stock)",
        np.where(
            out["Stok_Saat_Ini"] <= out["Reorder_Point_ROP"],
            "Perlu Reorder",
            np.where(out["Days_Of_Supply"] > 60, "Overstock", "Aman"),
        ),
    )

    # ABC Classification based on annual demand value
    out = out.sort_values("Nilai_Permintaan_Tahunan_IDR", ascending=False).reset_index(drop=True)
    total_val = out["Nilai_Permintaan_Tahunan_IDR"].sum()
    cum_pct = (out["Nilai_Permintaan_Tahunan_IDR"].cumsum() / total_val * 100) if total_val > 0 else pd.Series(0.0, index=out.index)
    out["Kelas_ABC"] = np.where(cum_pct <= 70, "A (Prioritas Tinggi)", np.where(cum_pct <= 90, "B (Menengah)", "C (Rendah)"))
    return out
