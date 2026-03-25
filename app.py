
import io
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="AOP Planner Dashboard", layout="wide")

DEFAULT_FILE = Path(__file__).parent / "DAAOP.csv"
MONTH_FORMAT = "%b-%Y"


@st.cache_data(show_spinner=False)
def load_data(file_bytes: bytes | None = None, filename: str | None = None) -> Dict[str, pd.DataFrame]:
    source_name = filename or DEFAULT_FILE.name
    suffix = Path(source_name).suffix.lower()

    if file_bytes is not None:
        if suffix == ".csv":
            raw = pd.read_csv(io.BytesIO(file_bytes))
        else:
            raw = pd.read_excel(io.BytesIO(file_bytes), sheet_name=0)
    else:
        raw = pd.read_csv(DEFAULT_FILE)

    raw.columns = [str(c).strip() for c in raw.columns]
    raw = raw[raw["Program Name"].notna()].copy()
    raw = raw[raw["Program Name"].astype(str).str.strip().ne("")].copy()

    id_cols = [
        "Sr. No.","Institute","Sales Vertical","Vertical Abv","Category","Cluster Code","Type",
        "Program Name","SFDC Code","SSD (T)","SED (T)","AO (T)","Fees","Inside sales Target",
        "#","Inside Sales SM","Inside Sales TL",
    ]
    summary_cols = [
        "TT Target","AOP Target","AOP GSV","A2E %","TT App Target","AOP Apps","Total GSV Till March 27",
    ]

    def is_month_col(col: str) -> bool:
        base = re.sub(r"\.(1|2)$", "", str(col))
        dt = pd.to_datetime(base, errors="coerce")
        return not pd.isna(dt)

    keep_cols = [c for c in raw.columns if c in id_cols + summary_cols or is_month_col(c)]
    raw = raw[keep_cols].copy()

    def classify_month_col(col: str) -> tuple[str, str]:
        col = str(col)
        if col.endswith(".1"):
            return col[:-2], "apps"
        if col.endswith(".2"):
            return col[:-2], "gsv"
        return col, "enrol"

    date_cols_enrol, date_cols_apps, date_cols_gsv = [], [], []
    for c in raw.columns:
        if is_month_col(c):
            _, block = classify_month_col(c)
            if block == "enrol":
                date_cols_enrol.append(c)
            elif block == "apps":
                date_cols_apps.append(c)
            else:
                date_cols_gsv.append(c)

    numeric_cols = [
        "Fees","Inside sales Target","TT Target","AOP Target","AOP GSV","A2E %",
        "TT App Target","AOP Apps","Total GSV Till March 27",
    ] + date_cols_enrol + date_cols_apps + date_cols_gsv

    for c in numeric_cols:
        if c in raw.columns:
            raw[c] = pd.to_numeric(raw[c], errors="coerce")

    for c in ["SSD (T)", "SED (T)", "AO (T)"]:
        if c in raw.columns:
            raw[c] = pd.to_datetime(raw[c], errors="coerce")

    def derive_base_program(row: pd.Series) -> str:
        code = str(row.get("SFDC Code", "")).strip()
        program = str(row.get("Program Name", "")).strip()
        if code and code.lower() != "nan":
            base = re.sub(r"([_-])\d{1,3}$", "", code)
            return base if base != code else code
        if program and program.lower() != "nan":
            tokens = program.split()
            if tokens and re.fullmatch(r"\d{1,3}(st|nd|rd|th)?", tokens[-1].lower()):
                return " ".join(tokens[:-1]).strip()
            return program
        return "Unknown"

    def derive_batch_number(row: pd.Series) -> str:
        code = str(row.get("SFDC Code", "")).strip()
        program = str(row.get("Program Name", "")).strip()
        m = re.search(r"([_-])(\d{1,3})$", code)
        if m:
            return m.group(2)
        tokens = program.split()
        if tokens:
            m2 = re.fullmatch(r"(\d{1,3})(st|nd|rd|th)?", tokens[-1].lower())
            if m2:
                return m2.group(1)
        return ""

    raw["Base Program"] = raw.apply(derive_base_program, axis=1)
    raw["Batch No"] = raw.apply(derive_batch_number, axis=1)

    batch_counts = raw.groupby("Base Program", as_index=False).agg(
        No_of_Batches=("SFDC Code", lambda s: pd.Series(s.astype(str).str.strip()).replace("nan", np.nan).nunique())
    )
    raw = raw.merge(batch_counts, on="Base Program", how="left")

    raw["Sales Window Days"] = (raw["SED (T)"] - raw["SSD (T)"]).dt.days + 1
    raw["Sales Window Days"] = raw["Sales Window Days"].where(raw["Sales Window Days"] > 0)
    raw["SSD to AO Gap"] = (raw["AO (T)"] - raw["SSD (T)"]).dt.days
    raw["SED to AO Gap"] = (raw["AO (T)"] - raw["SED (T)"]).dt.days
    raw["Likely Enrollments per Day"] = np.where(raw["Sales Window Days"] > 0, raw["AOP Target"] / raw["Sales Window Days"], np.nan)
    raw["Likely Applications per Day"] = np.where(raw["Sales Window Days"] > 0, raw["AOP Apps"] / raw["Sales Window Days"], np.nan)
    raw["Likely GSV per Day"] = np.where(raw["Sales Window Days"] > 0, raw["AOP GSV"] / raw["Sales Window Days"], np.nan)
    raw["Target Intensity"] = np.select(
        [
            raw["Likely Enrollments per Day"] >= 2,
            raw["Likely Enrollments per Day"] >= 1,
            raw["Likely Enrollments per Day"] >= 0.5,
        ],
        ["Very High", "High", "Medium"],
        default="Low",
    )

    def melt_block(cols: List[str], value_name: str) -> pd.DataFrame:
        idv = [c for c in id_cols + summary_cols + ["Base Program", "Batch No", "No_of_Batches"] if c in raw.columns]
        df2 = raw[idv + cols].copy()
        long_df = df2.melt(id_vars=idv, value_vars=cols, var_name="MonthRaw", value_name=value_name)
        long_df["MonthBase"] = long_df["MonthRaw"].astype(str).str.replace(r"\.(1|2)$", "", regex=True)
        long_df["Month"] = pd.to_datetime(long_df["MonthBase"], errors="coerce")
        long_df[value_name] = pd.to_numeric(long_df[value_name], errors="coerce").fillna(0)
        return long_df.drop(columns=["MonthRaw", "MonthBase"])

    enrol_long = melt_block(date_cols_enrol, "Enrollments")
    apps_long = melt_block(date_cols_apps, "Applications")
    gsv_long = melt_block(date_cols_gsv, "GSV_Cr")

    join_keys = ["Program Name", "SFDC Code", "Base Program", "Batch No", "No_of_Batches", "Month"]
    combined = enrol_long.merge(apps_long[join_keys + ["Applications"]], on=join_keys, how="left").merge(
        gsv_long[join_keys + ["GSV_Cr"]], on=join_keys, how="left"
    )
    combined["Applications"] = combined["Applications"].fillna(0)
    combined["GSV_Cr"] = combined["GSV_Cr"].fillna(0)
    combined = combined[combined["Month"].notna()].copy()
    combined["MonthLabel"] = combined["Month"].dt.strftime(MONTH_FORMAT)

    return {"raw": raw, "combined": combined, "source_name": source_name}


def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("Filters / Drawer")
    institute = st.sidebar.multiselect("Institute", sorted(df["Institute"].dropna().astype(str).unique().tolist()))
    category = st.sidebar.multiselect("Category", sorted(df["Category"].dropna().astype(str).unique().tolist()))
    vertical = st.sidebar.multiselect("Sales Vertical", sorted(df["Sales Vertical"].dropna().astype(str).unique().tolist()))
    sm = st.sidebar.multiselect("Inside Sales SM", sorted(df["Inside Sales SM"].dropna().astype(str).unique().tolist()))
    tl = st.sidebar.multiselect("Inside Sales TL", sorted(df["Inside Sales TL"].dropna().astype(str).unique().tolist()))
    base_program = st.sidebar.multiselect("Base Program", sorted(df["Base Program"].dropna().astype(str).unique().tolist()))

    min_month = df["Month"].min()
    max_month = df["Month"].max()
    month_range = st.sidebar.slider(
        "Month Range",
        min_value=min_month.to_pydatetime(),
        max_value=max_month.to_pydatetime(),
        value=(min_month.to_pydatetime(), max_month.to_pydatetime()),
        format="MMM YYYY",
    )

    filtered = df.copy()
    if institute:
        filtered = filtered[filtered["Institute"].isin(institute)]
    if category:
        filtered = filtered[filtered["Category"].isin(category)]
    if vertical:
        filtered = filtered[filtered["Sales Vertical"].isin(vertical)]
    if sm:
        filtered = filtered[filtered["Inside Sales SM"].isin(sm)]
    if tl:
        filtered = filtered[filtered["Inside Sales TL"].isin(tl)]
    if base_program:
        filtered = filtered[filtered["Base Program"].isin(base_program)]

    start_month, end_month = pd.to_datetime(month_range[0]), pd.to_datetime(month_range[1])
    filtered = filtered[(filtered["Month"] >= start_month) & (filtered["Month"] <= end_month)]

    st.sidebar.caption(f"Filtered rows: {len(filtered):,}")
    st.sidebar.caption(f"Base programs: {filtered['Base Program'].astype(str).nunique():,}")
    st.sidebar.caption(f"Batches: {filtered['SFDC Code'].astype(str).nunique():,}")
    return filtered


def format_int(x):
    return f"{x:,.0f}"

def format_cr(x):
    return f"₹ {x:,.2f} Cr"

def safe_first(series: pd.Series):
    s = series.dropna()
    return s.iloc[0] if not s.empty else np.nan

def safe_timeline(df: pd.DataFrame, start_col: str, end_col: str, y_col: str, color_col: str, title: str, hover_cols: list[str] | None = None):
    plot_df = df.copy()
    if plot_df.empty:
        return None
    plot_df = plot_df.loc[:, ~plot_df.columns.duplicated()].copy()
    needed = [start_col, end_col, y_col, color_col]
    if hover_cols:
        needed.extend([c for c in hover_cols if c in plot_df.columns])
    needed = [c for c in needed if c in plot_df.columns]
    plot_df = plot_df[needed].copy()
    plot_df[start_col] = pd.to_datetime(plot_df[start_col], errors="coerce")
    plot_df[end_col] = pd.to_datetime(plot_df[end_col], errors="coerce")
    plot_df = plot_df[plot_df[start_col].notna() & plot_df[end_col].notna()].copy()
    plot_df = plot_df[plot_df[end_col] >= plot_df[start_col]].copy()
    if plot_df.empty:
        return None
    plot_df[y_col] = plot_df[y_col].astype(str)

    fig = go.Figure()
    colors = {
        "Very High": "#d62728",
        "High": "#ff7f0e",
        "Medium": "#1f77b4",
        "Low": "#2ca02c",
    }
    for _, row in plot_df.iterrows():
        color = colors.get(str(row[color_col]), "#636efa")
        hover_text = ""
        for c in (hover_cols or []):
            if c in plot_df.columns:
                hover_text += f"{c}: {row[c]}<br>"
        fig.add_trace(
            go.Scatter(
                x=[row[start_col], row[end_col]],
                y=[row[y_col], row[y_col]],
                mode="lines",
                line=dict(width=14, color=color),
                name=str(row[color_col]),
                hovertemplate=hover_text + "<extra></extra>",
                showlegend=False,
            )
        )
    fig.update_layout(title=title, xaxis_title="Date", yaxis_title="", height=max(450, min(1200, 28 * len(plot_df))))
    fig.update_yaxes(autorange="reversed")
    return fig


def build_summary(filtered: pd.DataFrame, raw: pd.DataFrame, view_mode: str, family_choice: str | None = None):
    if view_mode == "Overall":
        summary = filtered.groupby(
            ["Institute","Program Name","SFDC Code","Base Program","Batch No","No_of_Batches","Category","Sales Vertical","Inside Sales SM","Inside Sales TL"],
            as_index=False,
        )[["Enrollments","Applications","GSV_Cr"]].sum()
        meta = raw[[
            "Program Name","SFDC Code","Base Program","Batch No","No_of_Batches","Fees","Inside sales Target","TT Target","AOP Target",
            "AOP GSV","A2E %","TT App Target","AOP Apps","Total GSV Till March 27","SSD (T)","SED (T)","AO (T)",
        ]].drop_duplicates(subset=["Program Name","SFDC Code"])
        summary = summary.merge(meta, on=["Program Name","SFDC Code","Base Program","Batch No","No_of_Batches"], how="left")
        label = "Program Summary"
    elif view_mode == "Unique Program":
        summary = filtered.groupby(
            ["Base Program","No_of_Batches","Institute","Category","Sales Vertical","Inside Sales SM","Inside Sales TL"],
            as_index=False,
        )[["Enrollments","Applications","GSV_Cr"]].sum()
        meta = raw.groupby(["Base Program","No_of_Batches"], as_index=False).agg(
            Fees=("Fees", "mean"),
            **{
                "Inside sales Target": ("Inside sales Target", "sum"),
                "TT Target": ("TT Target", "sum"),
                "AOP Target": ("AOP Target", "sum"),
                "AOP GSV": ("AOP GSV", "sum"),
                "TT App Target": ("TT App Target", "sum"),
                "AOP Apps": ("AOP Apps", "sum"),
                "Total GSV Till March 27": ("Total GSV Till March 27", "sum"),
                "SSD (T)": ("SSD (T)", "min"),
                "SED (T)": ("SED (T)", "max"),
                "AO (T)": ("AO (T)", "max"),
                "Program Name": ("Program Name", safe_first),
            },
        )
        summary = summary.merge(meta, on=["Base Program","No_of_Batches"], how="left")
        summary["A2E %"] = np.where(summary["Applications"] > 0, summary["Enrollments"] / summary["Applications"], np.nan)
        label = "Unique Program Summary"
    else:
        family_options = sorted(filtered["Base Program"].dropna().astype(str).unique().tolist())
        chosen_family = family_choice or (family_options[0] if family_options else None)
        family_filtered = filtered[filtered["Base Program"].astype(str) == str(chosen_family)].copy()
        summary = family_filtered.groupby(
            ["Institute","Program Name","SFDC Code","Base Program","Batch No","No_of_Batches","Category","Sales Vertical","Inside Sales SM","Inside Sales TL"],
            as_index=False,
        )[["Enrollments","Applications","GSV_Cr"]].sum()
        meta = raw[[
            "Program Name","SFDC Code","Base Program","Batch No","No_of_Batches","Fees","Inside sales Target","TT Target","AOP Target",
            "AOP GSV","A2E %","TT App Target","AOP Apps","Total GSV Till March 27","SSD (T)","SED (T)","AO (T)",
        ]].drop_duplicates(subset=["Program Name","SFDC Code"])
        summary = summary.merge(meta, on=["Program Name","SFDC Code","Base Program","Batch No","No_of_Batches"], how="left")
        label = f"Program Family Summary: {chosen_family}"
    return summary.sort_values(["GSV_Cr","Enrollments"], ascending=[False, False]), label


st.title("AOP Planner Dashboard")
uploaded = st.file_uploader("Upload AOP file", type=["csv", "xlsx"])
book = load_data(uploaded.getvalue(), uploaded.name) if uploaded is not None else load_data()
combined = book["combined"].copy()
raw = book["raw"].copy()
source_name = book["source_name"]
filtered = apply_filters(combined)
filtered_raw = raw[raw["SFDC Code"].isin(filtered["SFDC Code"].dropna().unique())].copy()

st.caption(f"Source: {source_name}")

tab1, tab2, tab3 = st.tabs(["Summary", "Inside Sales SM", "Prog. Dates Analysis"])

with tab1:
    st.subheader("Pill 1: Summary")
    view_mode = st.radio("Program View", ["Overall", "Unique Program", "Program Family"], horizontal=True)
    family_choice = None
    if view_mode == "Program Family":
        family_options = sorted(filtered["Base Program"].dropna().astype(str).unique().tolist())
        if family_options:
            family_choice = st.selectbox("Choose Base Program Family", family_options)
        else:
            st.warning("No program family available under selected filters.")

    display_scope = filtered.copy()
    if view_mode == "Program Family" and family_choice:
        display_scope = display_scope[display_scope["Base Program"].astype(str) == family_choice].copy()

    program_count = display_scope["SFDC Code"].astype(str).nunique() if view_mode != "Unique Program" else display_scope["Base Program"].astype(str).nunique()
    unique_count = display_scope["Base Program"].astype(str).nunique()
    batch_count = display_scope["SFDC Code"].astype(str).nunique()
    total_batch_families = display_scope[["Base Program","No_of_Batches"]].drop_duplicates()["No_of_Batches"].sum()

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Programs", format_int(program_count))
    k2.metric("Base Programs", format_int(unique_count))
    k3.metric("Batches", format_int(batch_count))
    k4.metric("Enrollments", format_int(display_scope["Enrollments"].sum()))
    k5.metric("Applications", format_int(display_scope["Applications"].sum()))
    conv = (display_scope["Enrollments"].sum() / display_scope["Applications"].sum()) if display_scope["Applications"].sum() else np.nan
    k6.metric("Actual A2E", "-" if pd.isna(conv) else f"{conv:.1%}")

    g1, g2, g3 = st.columns(3)
    with g1:
        st.metric("GSV", format_cr(display_scope["GSV_Cr"].sum()))
    with g2:
        avg_fee = raw[raw["SFDC Code"].isin(display_scope["SFDC Code"].dropna().unique())]["Fees"].mean()
        st.metric("Avg Fees", "-" if pd.isna(avg_fee) else f"₹ {avg_fee:,.0f}")
    with g3:
        st.metric("Total Batch Count", format_int(total_batch_families))

    monthly = display_scope.groupby("Month", as_index=False)[["Enrollments","Applications","GSV_Cr"]].sum().sort_values("Month")
    monthly["MonthLabel"] = monthly["Month"].dt.strftime(MONTH_FORMAT)

    st.plotly_chart(px.bar(monthly, x="MonthLabel", y="Enrollments", title="Monthly Enrollment Target"), use_container_width=True)
    st.plotly_chart(px.line(monthly, x="MonthLabel", y="Applications", markers=True, title="Monthly Application Requirement"), use_container_width=True)
    st.plotly_chart(px.area(monthly, x="MonthLabel", y="GSV_Cr", title="Monthly GSV (Cr)"), use_container_width=True)

    summary, summary_label = build_summary(filtered, raw, view_mode, family_choice)
    st.subheader(summary_label)
    st.dataframe(summary, use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Pill 2: Inside Sales SM Wise Report")
    sm_summary = filtered.groupby("Inside Sales SM", as_index=False).agg(
        Programs=("Base Program", "nunique"),
        Batches=("SFDC Code", "nunique"),
        Enrollments=("Enrollments", "sum"),
        Applications=("Applications", "sum"),
        GSV_Cr=("GSV_Cr", "sum"),
    )
    st.dataframe(sm_summary, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Pill 3: Prog. Dates Analysis")
    prog_dates = filtered_raw.copy()
    prog_dates = prog_dates[prog_dates["SSD (T)"].notna() | prog_dates["SED (T)"].notna() | prog_dates["AO (T)"].notna()].copy()

    timeline_choice = st.radio("Timeline grouping", ["Program", "Institute", "Inside Sales SM"], horizontal=True)

    gantt_view = prog_dates[prog_dates["SSD (T)"].notna() & prog_dates["SED (T)"].notna()].copy()
    if timeline_choice == "Program":
        gantt_view["Timeline Label"] = gantt_view["SFDC Code"].astype(str)
    elif timeline_choice == "Institute":
        gantt_view["Timeline Label"] = gantt_view["Institute"].astype(str) + " | " + gantt_view["SFDC Code"].astype(str)
    else:
        gantt_view["Timeline Label"] = gantt_view["Inside Sales SM"].astype(str) + " | " + gantt_view["SFDC Code"].astype(str)

    fig = safe_timeline(
        gantt_view,
        start_col="SSD (T)",
        end_col="SED (T)",
        y_col="Timeline Label",
        color_col="Target Intensity",
        title="Sales Window Timeline (SSD to SED)",
        hover_cols=["Institute","Base Program","Inside Sales SM","Inside Sales TL","AOP Target","AOP Apps","Sales Window Days","Likely Enrollments per Day"]
    )
    if fig is not None:
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No valid SSD and SED dates available for timeline.")

    prog_options = sorted(prog_dates["Base Program"].dropna().astype(str).unique().tolist())
    if prog_options:
        prog_focus = st.selectbox("Choose Base Program for detailed date view", prog_options)
        prog_focus_scope = prog_dates[
            (prog_dates["Base Program"].astype(str) == prog_focus) &
            (prog_dates["SSD (T)"].notna()) &
            (prog_dates["SED (T)"].notna())
        ].copy().sort_values("SSD (T)")

        fig2 = safe_timeline(
            prog_focus_scope,
            start_col="SSD (T)",
            end_col="SED (T)",
            y_col="SFDC Code",
            color_col="Inside Sales SM",
            title=f"Batch Timeline - {prog_focus}",
            hover_cols=["Institute","AOP_Target","Likely Enrollments per Day","AO (T)"]
        )
        if fig2 is not None:
            left, right = st.columns(2)
            with left:
                st.plotly_chart(fig2, use_container_width=True)
            with right:
                st.plotly_chart(
                    px.bar(prog_focus_scope, x="SFDC Code", y="Likely Enrollments per Day", color="Inside Sales SM", title=f"Likely Enrollments per Day - {prog_focus}"),
                    use_container_width=True
                )
            st.dataframe(prog_focus_scope[[
                "Institute","Program Name","SFDC Code","Inside Sales SM","Inside Sales TL",
                "SSD (T)","SED (T)","AO (T)","Sales Window Days","AOP Target","AOP Apps","AOP GSV",
                "Likely Enrollments per Day","Likely Applications per Day","Likely GSV per Day","Target Intensity"
            ]], use_container_width=True, hide_index=True)
        else:
            st.info("No valid timeline rows available for the selected base program.")
    else:
        st.info("No base program available for detailed date view.")

st.markdown("---")
st.markdown("Version v8 replaces Plotly Express timeline with a safer custom timeline to prevent the recurring timeline ValueError.")
