"""Streamlit Dashboard: Sistem Analitik Logistik & Supply Chain."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from logistics_analyzer import (
    analyze_carriers,
    analyze_inventory,
    analyze_routes,
    compute_shipment_kpis,
    detect_cost_and_delay_anomalies,
    prepare_shipment_df,
)
from sample_logistics_data import get_sample_inventory, get_sample_shipments

st.set_page_config(
    page_title="Sistem Analitik Logistik & Supply Chain",
    page_icon="🚚",
    layout="wide",
)

st.title("🚚 Sistem Analitik Logistik & Supply Chain")
st.caption(
    "Pemantauan performa pengiriman (OTD, Lead Time), efisiensi biaya & rute, skor kurir, "
    "deteksi anomali biaya/keterlambatan, serta kontrol inventori (Safety Stock, ROP, ABC)."
)


def _read_file(uploaded_file) -> pd.DataFrame:
    if uploaded_file.name.lower().endswith(".csv"):
        return pd.read_csv(uploaded_file)
    return pd.read_excel(uploaded_file)


with st.sidebar:
    st.header("1. Sumber Data Pengiriman")
    ship_source = st.radio(
        "Data Pengiriman:",
        ["Dataset Contoh Logistik", "Upload CSV / Excel"],
        key="ship_src",
    )
    if ship_source == "Upload CSV / Excel":
        up_ship = st.file_uploader("Unggah Data Pengiriman", type=["csv", "xlsx", "xls"], key="up_ship")
        if up_ship is not None:
            df_ship_raw = _read_file(up_ship)
        else:
            df_ship_raw = get_sample_shipments()
            st.info("Menampilkan dataset contoh sambil menunggu file diunggah.")
    else:
        df_ship_raw = get_sample_shipments()

    st.divider()
    st.header("2. Sumber Data Inventori")
    inv_source = st.radio(
        "Data Inventori:",
        ["Dataset Contoh Gudang", "Upload CSV / Excel"],
        key="inv_src",
    )
    if inv_source == "Upload CSV / Excel":
        up_inv = st.file_uploader("Unggah Data Inventori", type=["csv", "xlsx", "xls"], key="up_inv")
        if up_inv is not None:
            df_inv_raw = _read_file(up_inv)
        else:
            df_inv_raw = get_sample_inventory()
    else:
        df_inv_raw = get_sample_inventory()

    st.divider()
    st.header("3. Parameter Kontrol")
    z_anom = st.slider("Ambang Z-Score Anomali", min_value=1.5, max_value=4.0, value=2.5, step=0.1)
    service_level_map = {"90% (Z=1.28)": 1.28, "95% (Z=1.65)": 1.65, "99% (Z=2.33)": 2.33}
    sl_choice = st.selectbox("Target Service Level Inventori", list(service_level_map.keys()), index=1)
    service_z = service_level_map[sl_choice]

df_ship = prepare_shipment_df(df_ship_raw)

# Filter interaktif di bagian atas
with st.expander("🔍 Filter Data Pengiriman", expanded=False):
    f1, f2, f3 = st.columns(3)
    with f1:
        kurir_opts = sorted(df_ship["Kurir"].dropna().unique()) if "Kurir" in df_ship.columns else []
        sel_kurir = st.multiselect("Filter Kurir", kurir_opts, default=kurir_opts)
    with f2:
        moda_opts = sorted(df_ship["Moda_Transportasi"].dropna().unique()) if "Moda_Transportasi" in df_ship.columns else []
        sel_moda = st.multiselect("Filter Moda Transportasi", moda_opts, default=moda_opts)
    with f3:
        rute_opts = sorted(df_ship["Rute"].dropna().unique()) if "Rute" in df_ship.columns else []
        sel_rute = st.multiselect("Filter Rute", rute_opts, default=rute_opts)

if sel_kurir and "Kurir" in df_ship.columns:
    df_ship = df_ship[df_ship["Kurir"].isin(sel_kurir)]
if sel_moda and "Moda_Transportasi" in df_ship.columns:
    df_ship = df_ship[df_ship["Moda_Transportasi"].isin(sel_moda)]
if sel_rute and "Rute" in df_ship.columns:
    df_ship = df_ship[df_ship["Rute"].isin(sel_rute)]

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Ringkasan & Tren Pengiriman",
        "🛣️ Analisis Rute & Kurir",
        "🚨 Deteksi Anomali Biaya & Delay",
        "📦 Analitik Inventori (ROP & ABC)",
    ]
)

with tab1:
    kpis = compute_shipment_kpis(df_ship)
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Pengiriman", f"{kpis['total_shipments']:,}")
    k2.metric("On-Time Delivery (OTD)", f"{kpis['otd_rate_pct']}%")
    k3.metric("Rata-rata Lead Time", f"{kpis['avg_lead_time_days']} hari")
    k4.metric("Biaya Rata2 / Kg", f"Rp {kpis['avg_cost_per_kg_idr']:,.0f}")
    k5.metric("Tingkat Kendala/Rusak", f"{kpis['damage_rate_pct']}%")

    c_left, c_right = st.columns(2)
    with c_left:
        if {"Tanggal_Kirim", "Biaya_Kirim_IDR"}.issubset(df_ship.columns):
            daily = (
                df_ship.assign(Tanggal=pd.to_datetime(df_ship["Tanggal_Kirim"]).dt.date)
                .groupby("Tanggal", as_index=False)
                .agg(Total_Biaya=("Biaya_Kirim_IDR", "sum"), Jumlah=("ID_Pengiriman", "count"))
            )
            fig_trend = px.line(
                daily,
                x="Tanggal",
                y="Total_Biaya",
                markers=True,
                title="Tren Harian Total Biaya Pengiriman (IDR)",
            )
            st.plotly_chart(fig_trend, width="stretch")

    with c_right:
        if {"Jarak_Km", "Biaya_Kirim_IDR", "Moda_Transportasi"}.issubset(df_ship.columns):
            fig_scatter = px.scatter(
                df_ship,
                x="Jarak_Km",
                y="Biaya_Kirim_IDR",
                color="Moda_Transportasi",
                size="Berat_Kg" if "Berat_Kg" in df_ship.columns else None,
                hover_data=["ID_Pengiriman", "Kurir", "Rute"] if "ID_Pengiriman" in df_ship.columns else None,
                title="Kombinasi Jarak vs Biaya Kirim berdasarkan Moda",
            )
            st.plotly_chart(fig_scatter, width="stretch")

with tab2:
    st.subheader("Performa Kurir / Vendor")
    carrier_df = analyze_carriers(df_ship)
    if not carrier_df.empty:
        c1, c2 = st.columns([3, 2])
        with c1:
            st.dataframe(carrier_df, width="stretch")
        with c2:
            fig_car = px.bar(
                carrier_df,
                x="Kurir",
                y="Skor_Performa",
                color="OTD_Persen",
                text="Skor_Performa",
                color_continuous_scale="Tealgrn",
                title="Skor Performa Komposit Kurir (0-100)",
            )
            st.plotly_chart(fig_car, width="stretch")

    st.subheader("Analisis Rute Pengiriman")
    route_df = analyze_routes(df_ship)
    if not route_df.empty:
        st.dataframe(route_df, width="stretch")
        if "OTD_Persen" in route_df.columns:
            fig_route = px.bar(
                route_df,
                x="Rute",
                y="OTD_Persen",
                color="Rata2_Biaya_Per_Kg" if "Rata2_Biaya_Per_Kg" in route_df.columns else None,
                title="Persentase Tepat Waktu (OTD%) per Rute",
            )
            st.plotly_chart(fig_route, width="stretch")

with tab3:
    st.subheader(f"Deteksi Anomali Pengiriman (Z-Score > {z_anom})")
    anom_df = detect_cost_and_delay_anomalies(df_ship, z_threshold=z_anom)
    st.metric("Jumlah Pengiriman Anomali Terdeteksi", len(anom_df))
    if not anom_df.empty:
        st.dataframe(anom_df, width="stretch")
        csv_anom = anom_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Unduh Daftar Anomali (CSV)",
            data=csv_anom,
            file_name="anomali_logistik.csv",
            mime="text/csv",
        )
    else:
        st.success("Tidak ada anomali biaya/keterlambatan ekstrem pada ambang Z-score saat ini.")

with tab4:
    st.subheader("Kontrol Inventori: Safety Stock, Reorder Point (ROP), & Klasifikasi ABC")
    inv_res = analyze_inventory(df_inv_raw, service_level_z=service_z)

    i1, i2, i3, i4 = st.columns(4)
    i1.metric("Total SKU", len(inv_res))
    i2.metric("SKU Kritis / Perlu Reorder", int(inv_res["Status_Stok"].isin(["Kritis (Di Bawah Safety Stock)", "Perlu Reorder"]).sum()))
    i3.metric("SKU Overstock (>60 hari)", int((inv_res["Status_Stok"] == "Overstock").sum()))
    i4.metric("Total Nilai Stok", f"Rp {inv_res['Nilai_Stok_IDR'].sum():,.0f}")

    st.dataframe(inv_res, width="stretch")

    g1, g2 = st.columns(2)
    with g1:
        fig_inv = px.bar(
            inv_res,
            x="SKU",
            y=["Stok_Saat_Ini", "Reorder_Point_ROP", "Safety_Stock"],
            barmode="group",
            title="Perbandingan Stok Saat Ini vs ROP & Safety Stock",
        )
        st.plotly_chart(fig_inv, width="stretch")
    with g2:
        abc_summary = inv_res.groupby("Kelas_ABC", as_index=False)["Nilai_Permintaan_Tahunan_IDR"].sum()
        fig_abc = px.pie(
            abc_summary,
            names="Kelas_ABC",
            values="Nilai_Permintaan_Tahunan_IDR",
            title="Distribusi Nilai Permintaan Tahunan (Klasifikasi ABC)",
        )
        st.plotly_chart(fig_abc, width="stretch")
