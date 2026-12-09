"""Generator dataset contoh Logistik & Supply Chain (Pengiriman + Inventori)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def get_sample_shipments(seed: int = 42, n: int = 240) -> pd.DataFrame:
    """Generate realistic Indonesian logistics & shipment records."""
    rng = np.random.default_rng(seed)

    routes = [
        ("Jakarta", "Surabaya", 780),
        ("Jakarta", "Bandung", 150),
        ("Jakarta", "Medan", 1850),
        ("Surabaya", "Makassar", 980),
        ("Jakarta", "Semarang", 450),
        ("Bandung", "Yogyakarta", 420),
    ]
    route_idx = rng.integers(0, len(routes), size=n)
    asal = [routes[i][0] for i in route_idx]
    tujuan = [routes[i][1] for i in route_idx]
    jarak_km = np.array([routes[i][2] for i in route_idx], dtype=float) + rng.normal(0, 15, size=n)
    jarak_km = np.clip(jarak_km, 80, 2200).round(1)

    kurir = rng.choice(["JNE Cargo", "SiCepat Logistik", "DHL Express", "Pos Logistik"], size=n, p=[0.35, 0.30, 0.20, 0.15])
    moda = rng.choice(["Darat (Truk)", "Laut (Kontainer)", "Udara (Kargo)"], size=n, p=[0.60, 0.25, 0.15])

    berat_kg = rng.gamma(shape=3.0, scale=45.0, size=n).clip(5.0, 800.0).round(2)

    base_target_days = np.where(moda == "Udara (Kargo)", 2, np.where(moda == "Darat (Truk)", np.ceil(jarak_km / 450) + 1, np.ceil(jarak_km / 300) + 3))
    target_lead_time = base_target_days.astype(int)

    carrier_delay = np.where(kurir == "DHL Express", -0.3, np.where(kurir == "Pos Logistik", 1.2, 0.3))
    actual_lead_time = np.maximum(1, np.round(target_lead_time + carrier_delay + rng.normal(0.2, 1.1, size=n))).astype(int)

    rate_per_kg_km = np.where(moda == "Udara (Kargo)", 32.0, np.where(moda == "Darat (Truk)", 11.0, 6.5))
    biaya_kirim = (berat_kg * (jarak_km * rate_per_kg_km * 0.015 + 1800) * rng.uniform(0.9, 1.15, size=n)).round(0)
    # Inject a few cost anomalies
    anomaly_idx = rng.choice(n, size=5, replace=False)
    biaya_kirim[anomaly_idx] *= 2.8

    rusak_prob = np.where(kurir == "Pos Logistik", 0.08, np.where(kurir == "DHL Express", 0.015, 0.035))
    kondisi_barang = np.where(rng.random(n) < rusak_prob, "Rusak/Kendala", "Baik")

    dates = pd.date_range("2026-01-01", periods=90, freq="D")
    tanggal_kirim = rng.choice(dates, size=n)

    return pd.DataFrame(
        {
            "ID_Pengiriman": [f"SHP-{1000 + i}" for i in range(n)],
            "Tanggal_Kirim": pd.to_datetime(tanggal_kirim),
            "Asal": asal,
            "Tujuan": tujuan,
            "Rute": [f"{a} -> {t}" for a, t in zip(asal, tujuan)],
            "Jarak_Km": jarak_km,
            "Kurir": kurir,
            "Moda_Transportasi": moda,
            "Berat_Kg": berat_kg,
            "Target_Lead_Time_Hari": target_lead_time,
            "Actual_Lead_Time_Hari": actual_lead_time,
            "Biaya_Kirim_IDR": biaya_kirim,
            "Kondisi_Barang": kondisi_barang,
        }
    ).sort_values("Tanggal_Kirim").reset_index(drop=True)


def get_sample_inventory(seed: int = 42) -> pd.DataFrame:
    """Generate realistic warehouse inventory SKU data."""
    rng = np.random.default_rng(seed)
    skus = [
        ("SKU-001", "Elektronik - Sensor IoT", "Gudang Jakarta", 450, 18, 5, 120, 350000),
        ("SKU-002", "Karton Kemasan Box L", "Gudang Jakarta", 1200, 85, 4, 400, 15000),
        ("SKU-003", "Komponen Motor Listrik", "Gudang Surabaya", 95, 14, 7, 60, 850000),
        ("SKU-004", "Label Barcode Thermal", "Gudang Bandung", 3500, 40, 3, 500, 8000),
        ("SKU-005", "Pallet Kayu Standar", "Gudang Surabaya", 180, 22, 6, 100, 125000),
        ("SKU-006", "Baterai Lithium Pack", "Gudang Jakarta", 60, 12, 8, 80, 620000),
        ("SKU-007", "Stretch Film Roll", "Gudang Medan", 310, 15, 5, 90, 65000),
        ("SKU-008", "Valve Hidrolik Industri", "Gudang Surabaya", 42, 6, 10, 30, 1450000),
        ("SKU-009", "Lakban Bening 48mm", "Gudang Bandung", 2200, 65, 3, 300, 12000),
        ("SKU-010", "Modul GPS Tracker", "Gudang Jakarta", 110, 11, 7, 70, 480000),
    ]
    df = pd.DataFrame(
        skus,
        columns=[
            "SKU",
            "Nama_Produk",
            "Gudang",
            "Stok_Saat_Ini",
            "Permintaan_Harian_Rata2",
            "Lead_Time_Supplier_Hari",
            "Min_Order_Qty",
            "Harga_Unit_IDR",
        ],
    )
    df["Std_Permintaan_Harian"] = (df["Permintaan_Harian_Rata2"] * rng.uniform(0.15, 0.35, size=len(df))).round(2)
    return df
