"""
app.py - Smart Analytics Tool
A production-grade Streamlit application for automated CSV data analysis.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io
import warnings
warnings.filterwarnings("ignore")

from analyzer import DataAnalyzer

# ─────────────────────────────────────────────────────────────────
# Page Configuration
# ─────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Smart Analytics Tool",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────
# Custom CSS — Dark Industrial Aesthetic
# ─────────────────────────────────────────────────────────────────

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600;700&display=swap');

  html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
    background-color: #0d0f14;
    color: #e2e8f0;
  }

  /* Sidebar */
  section[data-testid="stSidebar"] {
    background: #111318;
    border-right: 1px solid #1e2330;
  }
  section[data-testid="stSidebar"] * { color: #c9d1e0 !important; }

  /* Headers */
  h1 { font-family: 'IBM Plex Mono', monospace; color: #38bdf8 !important; letter-spacing: -1px; }
  h2 { color: #94a3b8 !important; font-weight: 300; border-bottom: 1px solid #1e2330; padding-bottom: 6px; }
  h3 { color: #7dd3fc !important; font-size: 1rem !important; font-family: 'IBM Plex Mono', monospace; }

  /* Metric cards */
  [data-testid="metric-container"] {
    background: #13161e;
    border: 1px solid #1e2330;
    border-radius: 8px;
    padding: 12px 16px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.4);
  }
  [data-testid="metric-container"] label { color: #64748b !important; font-size: 0.75rem !important; text-transform: uppercase; letter-spacing: 1px; }
  [data-testid="metric-container"] [data-testid="stMetricValue"] { color: #38bdf8 !important; font-family: 'IBM Plex Mono', monospace; font-size: 1.6rem !important; }

  /* Tabs */
  .stTabs [data-baseweb="tab-list"] { background: #13161e; border-radius: 8px; padding: 4px; gap: 4px; }
  .stTabs [data-baseweb="tab"] { background: transparent; color: #64748b; border-radius: 6px; font-size: 0.85rem; font-weight: 600; }
  .stTabs [aria-selected="true"] { background: #1e2d3d !important; color: #38bdf8 !important; }

  /* Dataframes */
  [data-testid="stDataFrame"] { border: 1px solid #1e2330; border-radius: 8px; }

  /* File uploader */
  [data-testid="stFileUploader"] {
    border: 2px dashed #1e4a6a;
    border-radius: 12px;
    background: #0d1520;
    padding: 20px;
  }

  /* Buttons */
  .stDownloadButton > button {
    background: linear-gradient(135deg, #0369a1, #0284c7) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-weight: 600 !important;
    letter-spacing: 0.5px;
    padding: 8px 20px !important;
    transition: all 0.2s ease;
  }
  .stDownloadButton > button:hover { opacity: 0.85; transform: translateY(-1px); }

  /* Selectbox */
  [data-baseweb="select"] { background: #13161e !important; border-color: #1e2330 !important; }

  /* Expander */
  [data-testid="stExpander"] { background: #13161e; border: 1px solid #1e2330; border-radius: 8px; }

  /* Info / success / warning boxes */
  [data-testid="stAlert"] { border-radius: 8px; }

  /* Insight cards */
  .insight-card {
    background: #13161e;
    border-left: 3px solid #38bdf8;
    border-radius: 6px;
    padding: 12px 16px;
    margin: 6px 0;
    font-size: 0.92rem;
    line-height: 1.6;
  }

  /* Score badge */
  .score-badge {
    display: inline-block;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 2.5rem;
    font-weight: 700;
    padding: 16px 32px;
    border-radius: 12px;
    text-align: center;
  }

  /* Divider */
  hr { border-color: #1e2330; }

  /* Scrollbar */
  ::-webkit-scrollbar { width: 6px; height: 6px; }
  ::-webkit-scrollbar-track { background: #0d0f14; }
  ::-webkit-scrollbar-thumb { background: #1e2330; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────
# Helper: Plotly Theme
# ─────────────────────────────────────────────────────────────────

PLOTLY_LAYOUT = dict(
    paper_bgcolor="#13161e",
    plot_bgcolor="#0d0f14",
    font=dict(color="#94a3b8", family="IBM Plex Mono"),
    title_font=dict(color="#e2e8f0", size=14),
    xaxis=dict(gridcolor="#1e2330", linecolor="#1e2330", zerolinecolor="#1e2330"),
    yaxis=dict(gridcolor="#1e2330", linecolor="#1e2330", zerolinecolor="#1e2330"),
    colorway=["#38bdf8", "#34d399", "#f472b6", "#fb923c", "#a78bfa", "#fbbf24"],
    margin=dict(t=50, b=40, l=50, r=20),
)

ACCENT_COLORS = ["#38bdf8", "#34d399", "#f472b6", "#fb923c", "#a78bfa", "#fbbf24", "#e879f9", "#4ade80"]


def apply_theme(fig):
    fig.update_layout(**PLOTLY_LAYOUT)
    return fig


# ─────────────────────────────────────────────────────────────────
# Helper: CSV Loader & Validator
# ─────────────────────────────────────────────────────────────────

def load_csv(uploaded_file) -> tuple[pd.DataFrame | None, str | None]:
    """Load and validate a CSV file. Returns (df, error_message)."""
    try:
        # Try UTF-8 first, fallback to latin-1
        try:
            df = pd.read_csv(uploaded_file, encoding="utf-8")
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, encoding="latin-1")

        if df.empty:
            return None, "Uploaded CSV file is empty."
        if df.shape[1] < 2:
            return None, "CSV must have at least 2 columns."
        if df.shape[0] < 2:
            return None, "CSV must have at least 2 rows of data."

        # Strip whitespace from column names
        df.columns = df.columns.str.strip()

        return df, None

    except pd.errors.EmptyDataError:
        return None, "The file appears to be empty or has no parseable data."
    except pd.errors.ParserError as e:
        return None, f"CSV parsing error: {e}"
    except Exception as e:
        return None, f"Unexpected error loading file: {e}"


# ─────────────────────────────────────────────────────────────────
# Chart Generators
# ─────────────────────────────────────────────────────────────────

def render_histogram(df: pd.DataFrame, col: str) -> go.Figure:
    fig = px.histogram(
        df, x=col, nbins=40,
        title=f"Distribution — {col}",
        color_discrete_sequence=["#38bdf8"],
        opacity=0.85,
    )
    fig.update_traces(marker_line_color="#0d0f14", marker_line_width=0.5)
    return apply_theme(fig)


def render_boxplot(df: pd.DataFrame, col: str) -> go.Figure:
    fig = px.box(
        df, y=col,
        title=f"Box Plot — {col}",
        color_discrete_sequence=["#34d399"],
        points="outliers",
    )
    return apply_theme(fig)


def render_scatter(df: pd.DataFrame, x_col: str, y_col: str, color_col: str | None = None) -> go.Figure:
    fig = px.scatter(
        df, x=x_col, y=y_col,
        color=color_col if color_col else None,
        title=f"Scatter — {x_col} vs {y_col}",
        opacity=0.7,
        color_discrete_sequence=ACCENT_COLORS,
    )
    fig.update_traces(marker=dict(size=6))
    return apply_theme(fig)


def render_correlation_heatmap(corr_matrix: pd.DataFrame) -> go.Figure:
    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns.tolist(),
        y=corr_matrix.index.tolist(),
        colorscale=[
            [0.0, "#f472b6"],
            [0.5, "#1e2330"],
            [1.0, "#38bdf8"],
        ],
        zmid=0,
        text=corr_matrix.round(2).values,
        texttemplate="%{text}",
        textfont=dict(size=10, color="#e2e8f0"),
        hoverongaps=False,
    ))
    fig.update_layout(title="Correlation Heatmap", **PLOTLY_LAYOUT)
    return fig


def render_bar_chart(df: pd.DataFrame, col: str, top_n: int = 15) -> go.Figure:
    vc = df[col].value_counts().head(top_n).reset_index()
    vc.columns = [col, "Count"]
    fig = px.bar(
        vc, x=col, y="Count",
        title=f"Value Counts — {col} (Top {top_n})",
        color="Count",
        color_continuous_scale=["#1e4a6a", "#38bdf8"],
    )
    fig.update_layout(coloraxis_showscale=False)
    return apply_theme(fig)


def render_missing_bar(missing_df: pd.DataFrame) -> go.Figure:
    fig = px.bar(
        missing_df, x="Missing (%)", y="Column",
        orientation="h",
        title="Missing Value % by Column",
        color="Missing (%)",
        color_continuous_scale=["#1e4a6a", "#f472b6"],
    )
    fig.update_layout(yaxis=dict(autorange="reversed"), coloraxis_showscale=False)
    return apply_theme(fig)


def render_outlier_chart(outlier_df: pd.DataFrame) -> go.Figure:
    df_plot = outlier_df[outlier_df["Outlier Count"] > 0]
    if df_plot.empty:
        return None
    fig = px.bar(
        df_plot, x="Column", y="Outlier (%)",
        title="Outlier % by Column (IQR Method)",
        color="Outlier (%)",
        color_continuous_scale=["#1e4a6a", "#fb923c"],
    )
    fig.update_layout(coloraxis_showscale=False)
    return apply_theme(fig)


# ─────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown("## 🔬 Smart Analytics")
        st.markdown("*Automated CSV Intelligence*")
        st.divider()

        uploaded_file = st.file_uploader(
            "Upload CSV File",
            type=["csv"],
            help="Supports UTF-8 and Latin-1 encoded CSV files.",
        )

        st.divider()
        st.markdown("### ⚙️ Settings")

        head_n = st.slider("Preview rows", min_value=3, max_value=20, value=5)
        top_n_bar = st.slider("Bar chart top-N values", min_value=5, max_value=30, value=15)

        st.divider()
        st.markdown("### 📖 About")
        st.caption(
            "Smart Analytics Tool automatically profiles your CSV data, "
            "generates visualizations, detects anomalies, and exports clean datasets."
        )
        st.caption("Built with Streamlit · Plotly · Pandas · NumPy")

    return uploaded_file, head_n, top_n_bar


# ─────────────────────────────────────────────────────────────────
# Tab Renderers
# ─────────────────────────────────────────────────────────────────

def tab_preview(analyzer: DataAnalyzer, head_n: int):
    st.markdown("## 📋 Dataset Preview")

    shape = analyzer.get_shape()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows", f"{shape['rows']:,}")
    col2.metric("Columns", shape["columns"])
    col3.metric("Numerical", len(analyzer.numerical_cols))
    col4.metric("Categorical", len(analyzer.categorical_cols))

    st.divider()

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### 🔼 Head")
        st.dataframe(analyzer.get_head(head_n), use_container_width=True)
    with c2:
        st.markdown("### 🔽 Tail")
        st.dataframe(analyzer.get_tail(head_n), use_container_width=True)

    st.divider()
    st.markdown("### 🗂️ Column Information")
    st.dataframe(analyzer.get_column_info(), use_container_width=True)


def tab_missing(analyzer: DataAnalyzer):
    st.markdown("## ❓ Missing Value Analysis")

    total = analyzer.total_missing_count()
    total_cells = analyzer.df.shape[0] * analyzer.df.shape[1]
    pct = round(total / total_cells * 100, 2) if total_cells > 0 else 0

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Missing Cells", f"{total:,}")
    c2.metric("Missing (%)", f"{pct}%")
    c3.metric("Complete Rows", f"{int(analyzer.df.dropna().shape[0]):,}")

    st.divider()
    missing_df = analyzer.missing_value_analysis()

    if missing_df.empty:
        st.success("🎉 No missing values detected in this dataset!")
    else:
        st.markdown("### Missing Value Table")
        st.dataframe(missing_df, use_container_width=True)

        st.markdown("### Missing Value Distribution")
        fig = render_missing_bar(missing_df)
        st.plotly_chart(fig, use_container_width=True)

        # Heatmap for smaller datasets
        if analyzer.df.shape[1] <= 30 and analyzer.df.shape[0] <= 500:
            st.markdown("### Missing Value Heatmap")
            mask = analyzer.missing_heatmap_data().astype(int)
            fig2 = px.imshow(
                mask.T,
                color_continuous_scale=["#13161e", "#f472b6"],
                title="Missing Value Map (Pink = Missing)",
                labels=dict(x="Row Index", y="Column", color="Missing"),
                aspect="auto",
            )
            fig2.update_layout(**PLOTLY_LAYOUT, coloraxis_showscale=False)
            st.plotly_chart(fig2, use_container_width=True)


def tab_statistics(analyzer: DataAnalyzer):
    st.markdown("## 📊 Statistical Summary")

    st.markdown("### 🔢 Numerical Summary")
    num_summary = analyzer.numerical_summary()
    if num_summary.empty:
        st.info("No numerical columns found.")
    else:
        st.dataframe(num_summary.style.background_gradient(cmap="Blues", axis=0), use_container_width=True)

    st.divider()
    st.markdown("### 🏷️ Categorical Summary")
    cat_summary = analyzer.categorical_summary()
    if cat_summary.empty:
        st.info("No categorical columns found.")
    else:
        st.dataframe(cat_summary, use_container_width=True)


def tab_visualizations(analyzer: DataAnalyzer, top_n_bar: int):
    st.markdown("## 📈 Dynamic Visualizations")

    if not analyzer.numerical_cols and not analyzer.categorical_cols:
        st.warning("No columns available for visualization.")
        return

    # ── Histogram ──────────────────────────────────
    if analyzer.numerical_cols:
        st.markdown("### 📊 Histogram")
        hist_col = st.selectbox("Select column for histogram", analyzer.numerical_cols, key="hist_col")
        st.plotly_chart(render_histogram(analyzer.df, hist_col), use_container_width=True)

        st.divider()

        # ── Box Plot ──────────────────────────────────
        st.markdown("### 📦 Box Plot")
        box_col = st.selectbox("Select column for box plot", analyzer.numerical_cols, key="box_col")
        group_col = st.selectbox(
            "Group by (optional)", ["None"] + analyzer.categorical_cols, key="box_group"
        )
        if group_col != "None":
            fig_box = px.box(
                analyzer.df, y=box_col, x=group_col,
                color=group_col,
                title=f"Box Plot — {box_col} grouped by {group_col}",
                color_discrete_sequence=ACCENT_COLORS,
            )
            st.plotly_chart(apply_theme(fig_box), use_container_width=True)
        else:
            st.plotly_chart(render_boxplot(analyzer.df, box_col), use_container_width=True)

        st.divider()

        # ── Scatter Plot ──────────────────────────────
        if len(analyzer.numerical_cols) >= 2:
            st.markdown("### 🔵 Scatter Plot")
            c1, c2, c3 = st.columns(3)
            x_col = c1.selectbox("X axis", analyzer.numerical_cols, key="scatter_x")
            y_col = c2.selectbox("Y axis", analyzer.numerical_cols,
                                 index=min(1, len(analyzer.numerical_cols) - 1), key="scatter_y")
            color_col = c3.selectbox("Color by (optional)",
                                     ["None"] + analyzer.categorical_cols, key="scatter_color")
            fig_scatter = render_scatter(
                analyzer.df, x_col, y_col,
                color_col if color_col != "None" else None
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

        st.divider()

        # ── Correlation Heatmap ───────────────────────
        st.markdown("### 🌡️ Correlation Heatmap")
        corr = analyzer.correlation_matrix()
        if corr.empty:
            st.info("Need at least 2 numerical columns for correlation.")
        else:
            st.plotly_chart(render_correlation_heatmap(corr), use_container_width=True)

    st.divider()

    # ── Bar Chart ─────────────────────────────────
    if analyzer.categorical_cols:
        st.markdown("### 📊 Bar Chart")
        bar_col = st.selectbox("Select categorical column", analyzer.categorical_cols, key="bar_col")
        st.plotly_chart(render_bar_chart(analyzer.df, bar_col, top_n=top_n_bar), use_container_width=True)
    elif analyzer.numerical_cols:
        st.markdown("### 📊 Bar Chart (Numerical Binned)")
        bar_col2 = st.selectbox("Select numerical column", analyzer.numerical_cols, key="bar_num")
        binned = pd.cut(analyzer.df[bar_col2], bins=10).value_counts().reset_index()
        binned.columns = ["Bin", "Count"]
        binned["Bin"] = binned["Bin"].astype(str)
        fig_bar = px.bar(binned, x="Bin", y="Count", title=f"Binned Distribution — {bar_col2}",
                         color_discrete_sequence=["#38bdf8"])
        st.plotly_chart(apply_theme(fig_bar), use_container_width=True)


def tab_insights(analyzer: DataAnalyzer):
    st.markdown("## 💡 Smart Insights")

    # Quality Score
    score = analyzer.data_quality_score()
    if score >= 80:
        color, label = "#34d399", "EXCELLENT"
    elif score >= 60:
        color, label = "#fbbf24", "MODERATE"
    else:
        color, label = "#f472b6", "NEEDS WORK"

    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown(
            f"""<div style="text-align:center; padding: 24px;">
              <div style="font-family: 'IBM Plex Mono'; font-size: 0.75rem; color: #64748b; 
                          letter-spacing: 2px; margin-bottom: 8px;">DATA QUALITY SCORE</div>
              <div style="font-family: 'IBM Plex Mono'; font-size: 3.5rem; font-weight: 700;
                          color: {color}; line-height: 1;">{score}</div>
              <div style="font-size: 0.8rem; color: #64748b; margin-top: 4px;">/ 100</div>
              <div style="font-family: 'IBM Plex Mono'; font-size: 0.7rem; color: {color};
                          margin-top: 12px; letter-spacing: 3px;">{label}</div>
            </div>""",
            unsafe_allow_html=True
        )
    with col2:
        # Gauge chart
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=score,
            gauge=dict(
                axis=dict(range=[0, 100], tickfont=dict(color="#64748b")),
                bar=dict(color=color),
                bgcolor="#13161e",
                bordercolor="#1e2330",
                steps=[
                    dict(range=[0, 60], color="#1a0f14"),
                    dict(range=[60, 80], color="#1a1a0f"),
                    dict(range=[80, 100], color="#0f1a14"),
                ],
            ),
            number=dict(font=dict(color=color, family="IBM Plex Mono"), suffix="/100"),
            domain=dict(x=[0, 1], y=[0, 1]),
        ))
        fig_gauge.update_layout(
            paper_bgcolor="#13161e",
            font=dict(color="#94a3b8"),
            height=220,
            margin=dict(t=20, b=10, l=20, r=20),
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

    st.divider()
    st.markdown("### 🔍 Auto-Generated Insights")

    insights = analyzer.generate_insights()
    for insight in insights:
        st.markdown(f'<div class="insight-card">{insight}</div>', unsafe_allow_html=True)

    st.divider()

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### 🔗 Top Correlations")
        top_corr = analyzer.top_correlations(8)
        if top_corr.empty:
            st.info("No correlations available.")
        else:
            st.dataframe(top_corr, use_container_width=True)

    with c2:
        st.markdown("### 📍 Outlier Summary")
        outlier_df = analyzer.detect_outliers_iqr()
        if outlier_df.empty:
            st.info("No numerical columns to analyze.")
        else:
            st.dataframe(outlier_df, use_container_width=True)

    # Outlier chart
    outlier_fig = render_outlier_chart(analyzer.detect_outliers_iqr())
    if outlier_fig:
        st.plotly_chart(outlier_fig, use_container_width=True)


def tab_export(analyzer: DataAnalyzer, filename: str):
    st.markdown("## 📥 Export")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("### 🧹 Download Cleaned Dataset")
        st.markdown(
            "Cleaned dataset includes: duplicate removal, "
            "median imputation for numerics, mode imputation for categoricals, "
            "and removal of fully empty columns."
        )
        cleaned = analyzer.get_cleaned_df()
        st.markdown(f"**Shape:** {cleaned.shape[0]:,} rows × {cleaned.shape[1]} columns")
        csv_bytes = cleaned.to_csv(index=False).encode("utf-8")
        clean_name = filename.replace(".csv", "_cleaned.csv")
        st.download_button(
            "⬇️ Download Cleaned CSV",
            data=csv_bytes,
            file_name=clean_name,
            mime="text/csv",
        )

    with c2:
        st.markdown("### 📄 Download Analysis Report")
        st.markdown(
            "Full text report includes: dataset shape, missing value analysis, "
            "numerical & categorical summaries, top correlations, outlier report, "
            "and smart insights."
        )
        report_text = analyzer.generate_text_report()
        report_name = filename.replace(".csv", "_report.txt")
        st.download_button(
            "⬇️ Download Report (.txt)",
            data=report_text.encode("utf-8"),
            file_name=report_name,
            mime="text/plain",
        )

    st.divider()
    st.markdown("### 📊 Report Preview")
    with st.expander("View full report text"):
        st.code(report_text, language="text")


# ─────────────────────────────────────────────────────────────────
# Main App
# ─────────────────────────────────────────────────────────────────

def main():
    uploaded_file, head_n, top_n_bar = render_sidebar()

    # ── Hero Header ──────────────────────────────
    st.markdown(
        """
        <div style="padding: 24px 0 8px 0;">
          <h1 style="font-size: 2.2rem; margin-bottom: 4px;">
            🔬 Smart Analytics Tool
          </h1>
          <p style="color: #64748b; font-size: 1rem; margin: 0;">
            Upload any CSV — get instant intelligence.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    # ── No file state ─────────────────────────────
    if uploaded_file is None:
        st.markdown(
            """
            <div style="text-align:center; padding: 60px 20px;">
              <div style="font-size: 4rem; margin-bottom: 16px;">📂</div>
              <div style="font-family: 'IBM Plex Mono'; font-size: 1.1rem; color: #38bdf8; margin-bottom: 8px;">
                No file uploaded yet
              </div>
              <div style="color: #64748b; font-size: 0.9rem; max-width: 480px; margin: 0 auto;">
                Use the sidebar to upload a <strong style="color:#94a3b8">.csv</strong> file.
                The tool will automatically profile your data, generate visualizations,
                detect anomalies, and score data quality.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Feature grid
        features = [
            ("📋", "Dataset Preview", "Head, tail, shape & column types"),
            ("❓", "Missing Values", "Count, %, and heatmap visualization"),
            ("📊", "Statistics", "Numerical & categorical summaries"),
            ("📈", "Visualizations", "Histogram, box, scatter, heatmap, bar"),
            ("💡", "Smart Insights", "Auto-generated intelligence & quality score"),
            ("📥", "Export", "Cleaned CSV + full text report"),
        ]
        cols = st.columns(3)
        for i, (icon, title, desc) in enumerate(features):
            with cols[i % 3]:
                st.markdown(
                    f"""<div style="background:#13161e; border:1px solid #1e2330; border-radius:8px;
                                   padding:20px; margin-bottom:12px; text-align:center;">
                          <div style="font-size:1.8rem; margin-bottom:8px;">{icon}</div>
                          <div style="font-family:'IBM Plex Mono'; color:#38bdf8; font-size:0.85rem;
                                      font-weight:600; margin-bottom:4px;">{title}</div>
                          <div style="color:#64748b; font-size:0.78rem;">{desc}</div>
                        </div>""",
                    unsafe_allow_html=True,
                )
        return

    # ── Load & Validate ────────────────────────────
    with st.spinner("Loading and validating CSV..."):
        df, error = load_csv(uploaded_file)

    if error:
        st.error(f"❌ **File Error:** {error}")
        return

    st.success(
        f"✅ **{uploaded_file.name}** loaded — "
        f"{df.shape[0]:,} rows × {df.shape[1]} columns "
        f"({uploaded_file.size / 1024:.1f} KB)"
    )

    # ── Build Analyzer ─────────────────────────────
    analyzer = DataAnalyzer(df)

    # ── Tabs ───────────────────────────────────────
    tabs = st.tabs([
        "📋 Preview",
        "❓ Missing Values",
        "📊 Statistics",
        "📈 Visualizations",
        "💡 Insights",
        "📥 Export",
    ])

    with tabs[0]:
        tab_preview(analyzer, head_n)
    with tabs[1]:
        tab_missing(analyzer)
    with tabs[2]:
        tab_statistics(analyzer)
    with tabs[3]:
        tab_visualizations(analyzer, top_n_bar)
    with tabs[4]:
        tab_insights(analyzer)
    with tabs[5]:
        tab_export(analyzer, uploaded_file.name)


if __name__ == "__main__":
    main()
