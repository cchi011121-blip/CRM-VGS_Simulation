## energy_url = "https://docs.google.com/spreadsheets/d/19Mz3zEF2hoGoz97bC8SBCUwjwaoIPq1c/export?format=csv&gid=1394642103#gid=1394642103"
## pet_url = "https://docs.google.com/spreadsheets/d/1jnB8lLBtZa65ZG_MQvok7FrUWSgx42aD/export?format=csv&gid=164092648#gid=164092648"

import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
from scipy.spatial import ConvexHull

st.set_page_config(layout="wide")

# ===============================
# 数据加载
# ===============================
@st.cache_data
def load_data():

    energy_url = "https://docs.google.com/spreadsheets/d/19Mz3zEF2hoGoz97bC8SBCUwjwaoIPq1c/export?format=csv&gid=1394642103#gid=1394642103"
    pet_url = "https://docs.google.com/spreadsheets/d/1jnB8lLBtZa65ZG_MQvok7FrUWSgx42aD/export?format=csv&gid=164092648#gid=164092648"

    energy = pd.read_csv(energy_url)
    pet = pd.read_csv(pet_url)

    energy.columns = energy.columns.str.strip()
    pet.columns = pet.columns.str.strip()

    # Energy处理
    energy = energy.rename(columns={
        "季节": "season",
        "高宽比": "H_W",
        "朝向": "orientation",
        "Category": "strategy",
        "Case": "case",
        "Saving_Pct": "delta_EUI"
    })

    energy["case"] = energy["case"].astype(str).str.extract(r"(\d+)$")
    energy["strategy"] = energy["strategy"].str.upper()

    # PET处理
    pet = pet.rename(columns={
        "季节": "season",
        "高宽比": "H_W",
        "朝向": "orientation"
    })

    pet_long = pet.melt(
        id_vars=["season", "H_W", "orientation", "Time"],
        var_name="strategy_case",
        value_name="delta_PET"
    )

    pet_long["strategy"] = pet_long["strategy_case"].str.replace(r"\d+$", "", regex=True)
    pet_long["case"] = pet_long["strategy_case"].str.extract(r"(\d+)$")

    pet_long["strategy"] = pet_long["strategy"].replace({"SPC": "SPFC"})
    pet_long["strategy"] = pet_long["strategy"].str.upper()

    pet_avg = pet_long.groupby(
        ["season", "H_W", "orientation", "strategy", "case"],
        as_index=False
    )["delta_PET"].mean()

    df = pd.merge(
        energy,
        pet_avg,
        on=["season", "H_W", "orientation", "strategy", "case"],
        how="inner"
    )

    return df


df = load_data()

if df.empty:
    st.error("❌ 数据为空，请检查数据匹配")
    st.stop()

# ===============================
# 颜色
# ===============================
color_map = {
    "SPFC": "blue",
    "100F": "red",
    "50F": "green",
    "JC": "orange",
    "DB": "purple",
    "KB": "gray"
}

# ===============================
# 页面导航
# ===============================
page = st.sidebar.radio(
    "导航",
    ["总览（协同区）", "趋势分析（敏感性）", "协同分析（云团）", "典型案例（机制验证）", "数据"]
)

# ===============================
# 总览
# ===============================
def show_overview():
    st.title("协同效应区识别")

    season = st.selectbox("季节", df["season"].unique())
    data = df[df["season"] == season]

    fig = px.scatter(
        data,
        x="delta_EUI",
        y="delta_PET",
        color="strategy",
        color_discrete_map=color_map
    )

    fig.add_hline(y=0, line_dash="dash")
    fig.add_vline(x=0, line_dash="dash")

    st.plotly_chart(fig, width='stretch')

    best = data[(data["delta_EUI"] > 0) & (data["delta_PET"] < 0)]
    if not best.empty:
        best_case = best.loc[best["delta_PET"].idxmin()]
        st.success(
            f"最优协同策略：{best_case['strategy']} | "
            f"PET={best_case['delta_PET']:.2f}°C | "
            f"节能={best_case['delta_EUI']:.2f}%"
        )

# ===============================
# 趋势分析
# ===============================
def show_trend():
    st.title("H/W敏感性分析")

    season = st.selectbox("季节", df["season"].unique())
    orientation = st.selectbox("朝向", df["orientation"].unique())
    metric = st.radio("指标", ["delta_EUI", "delta_PET"])

    data = df[
        (df["season"] == season) &
        (df["orientation"] == orientation)
    ]

    fig = px.line(
        data,
        x="H_W",
        y=metric,
        color="strategy",
        color_discrete_map=color_map,
        markers=True
    )

    st.plotly_chart(fig, width='stretch')

# ===============================
# 协同分析（🔥云团版本）
# ===============================
def show_scatter():
    st.title("协同分布（云团结构）")

    season = st.selectbox("季节", df["season"].unique())
    data = df[df["season"] == season]

    fig = px.scatter(
        data,
        x="delta_EUI",
        y="delta_PET",
        color="strategy",
        color_discrete_map=color_map
    )

    # 🔥 添加凸包云团
    for strategy in data["strategy"].unique():
        subset = data[data["strategy"] == strategy]

        if len(subset) < 3:
            continue

        points = subset[["delta_EUI", "delta_PET"]].values

        try:
            hull = ConvexHull(points)
            hull_points = points[hull.vertices]

            fig.add_trace(
                dict(
                    type="scatter",
                    x=np.append(hull_points[:, 0], hull_points[0, 0]),
                    y=np.append(hull_points[:, 1], hull_points[0, 1]),
                    fill="toself",
                    fillcolor=color_map.get(strategy, "gray"),
                    opacity=0.15,
                    line=dict(color=color_map.get(strategy, "gray")),
                    showlegend=False
                )
            )
        except:
            continue

    fig.add_hline(y=0, line_dash="dash")
    fig.add_vline(x=0, line_dash="dash")

    st.plotly_chart(fig, width='stretch')

    st.info("半透明区域表示不同策略的性能分布范围（云团），用于识别协同潜力与稳定性")

# ===============================
# 典型案例
# ===============================
def show_compare():
    st.title("典型案例机制验证")

    season = st.selectbox("季节", df["season"].unique())
    data = df[df["season"] == season]

    best = data[(data["delta_EUI"] > 0) & (data["delta_PET"] < 0)]

    if best.empty:
        st.warning("无协同最优解")
        return

    target = best.loc[best["delta_PET"].idxmin()]

    subset = data[
        (data["case"] == target["case"]) &
        (data["H_W"] == target["H_W"]) &
        (data["orientation"] == target["orientation"])
    ]

    st.subheader(
        f"H/W={target['H_W']} | {target['orientation']} | Case={target['case']}"
    )

    col1, col2 = st.columns(2)

    with col1:
        fig1 = px.bar(subset, x="strategy", y="delta_EUI", color="strategy",
                      color_discrete_map=color_map)
        st.plotly_chart(fig1, width='stretch')

    with col2:
        fig2 = px.bar(subset, x="strategy", y="delta_PET", color="strategy",
                      color_discrete_map=color_map)
        st.plotly_chart(fig2, width='stretch')

    spfc = subset[subset["strategy"] == "SPFC"]
    f100 = subset[subset["strategy"] == "100F"]

    if not spfc.empty and not f100.empty:
        st.success(
            f"SPFC较100F：PET降低 {spfc['delta_PET'].values[0] - f100['delta_PET'].values[0]:.2f}°C，"
            f"节能提升 {spfc['delta_EUI'].values[0] - f100['delta_EUI'].values[0]:.2f}%"
        )

# ===============================
# 数据
# ===============================
def show_table():
    st.dataframe(df, width='stretch')

# ===============================
# 路由
# ===============================
if page == "总览（协同区）":
    show_overview()
elif page == "趋势分析（敏感性）":
    show_trend()
elif page == "协同分析（云团）":
    show_scatter()
elif page == "典型案例（机制验证）":
    show_compare()
elif page == "数据":
    show_table()
