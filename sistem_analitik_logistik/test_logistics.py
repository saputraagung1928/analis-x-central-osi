"""Unit tests for Supply Chain & Logistics Analytics Engine."""

import pandas as pd

from logistics_analyzer import (
    analyze_carriers,
    analyze_inventory,
    analyze_routes,
    compute_shipment_kpis,
    detect_cost_and_delay_anomalies,
)
from sample_logistics_data import get_sample_inventory, get_sample_shipments


def test_kpis_on_sample_shipments():
    df = get_sample_shipments(n=100)
    kpis = compute_shipment_kpis(df)
    assert kpis["total_shipments"] == 100
    assert 0.0 <= kpis["otd_rate_pct"] <= 100.0
    assert kpis["total_cost_idr"] > 0
    assert kpis["avg_cost_per_kg_idr"] > 0


def test_routes_and_carriers():
    df = get_sample_shipments(n=120)
    routes = analyze_routes(df)
    carriers = analyze_carriers(df)
    assert not routes.empty
    assert "OTD_Persen" in routes.columns
    assert not carriers.empty
    assert "Skor_Performa" in carriers.columns
    assert carriers["Skor_Performa"].is_monotonic_decreasing


def test_anomaly_detection_catches_extreme_cost():
    df = pd.DataFrame(
        {
            "ID_Pengiriman": [f"S{i}" for i in range(10)],
            "Berat_Kg": [10.0] * 10,
            "Biaya_Kirim_IDR": [100000] * 9 + [2500000],
            "Target_Lead_Time_Hari": [2] * 10,
            "Actual_Lead_Time_Hari": [2] * 10,
        }
    )
    anoms = detect_cost_and_delay_anomalies(df, z_threshold=2.0)
    assert len(anoms) == 1
    assert anoms["ID_Pengiriman"].iloc[0] == "S9"


def test_inventory_rop_and_abc():
    inv = get_sample_inventory()
    res = analyze_inventory(inv, service_level_z=1.65)
    assert len(res) == len(inv)
    assert (res["Reorder_Point_ROP"] >= res["Safety_Stock"]).all()
    assert set(res["Kelas_ABC"]).issubset({"A (Prioritas Tinggi)", "B (Menengah)", "C (Rendah)"})
