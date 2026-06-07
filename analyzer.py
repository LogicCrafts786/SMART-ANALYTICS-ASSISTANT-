"""
analyzer.py - Core Analytics Engine for Smart Analytics Tool
Senior Python Developer & Data Scientist Implementation
"""

import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings("ignore")


class DataAnalyzer:
    """
    Core analytics engine that performs all data analysis operations.
    Designed for extensibility and clean separation of concerns.
    """

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.original_df = df.copy()
        self._numerical_cols = None
        self._categorical_cols = None
        self._missing_analysis = None
        self._outlier_report = None

    # ─────────────────────────────────────────────
    # Column Classification
    # ─────────────────────────────────────────────

    @property
    def numerical_cols(self) -> list:
        if self._numerical_cols is None:
            self._numerical_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        return self._numerical_cols

    @property
    def categorical_cols(self) -> list:
        if self._categorical_cols is None:
            self._categorical_cols = self.df.select_dtypes(include=["object", "category"]).columns.tolist()
        return self._categorical_cols

    # ─────────────────────────────────────────────
    # Dataset Preview
    # ─────────────────────────────────────────────

    def get_head(self, n: int = 5) -> pd.DataFrame:
        return self.df.head(n)

    def get_tail(self, n: int = 5) -> pd.DataFrame:
        return self.df.tail(n)

    def get_shape(self) -> dict:
        return {"rows": self.df.shape[0], "columns": self.df.shape[1]}

    def get_column_info(self) -> pd.DataFrame:
        info = pd.DataFrame({
            "Column": self.df.columns,
            "Data Type": self.df.dtypes.values,
            "Non-Null Count": self.df.count().values,
            "Null Count": self.df.isnull().sum().values,
            "Unique Values": self.df.nunique().values,
            "Sample Value": [self.df[col].dropna().iloc[0] if not self.df[col].dropna().empty else "N/A"
                             for col in self.df.columns],
        })
        return info.reset_index(drop=True)

    # ─────────────────────────────────────────────
    # Missing Value Analysis
    # ─────────────────────────────────────────────

    def missing_value_analysis(self) -> pd.DataFrame:
        if self._missing_analysis is not None:
            return self._missing_analysis

        total = self.df.isnull().sum()
        percent = (total / len(self.df)) * 100
        dtypes = self.df.dtypes

        report = pd.DataFrame({
            "Column": total.index,
            "Missing Count": total.values,
            "Missing (%)": percent.round(2).values,
            "Data Type": dtypes.values,
            "Completeness (%)": (100 - percent).round(2).values,
        })
        report = report[report["Missing Count"] > 0].sort_values("Missing Count", ascending=False)
        self._missing_analysis = report.reset_index(drop=True)
        return self._missing_analysis

    def total_missing_count(self) -> int:
        return int(self.df.isnull().sum().sum())

    def missing_heatmap_data(self) -> pd.DataFrame:
        """Returns boolean mask for missing values (useful for heatmaps)."""
        return self.df.isnull()

    # ─────────────────────────────────────────────
    # Statistical Summary
    # ─────────────────────────────────────────────

    def numerical_summary(self) -> pd.DataFrame:
        if not self.numerical_cols:
            return pd.DataFrame()
        summary = self.df[self.numerical_cols].describe().T
        summary["skewness"] = self.df[self.numerical_cols].skew()
        summary["kurtosis"] = self.df[self.numerical_cols].kurt()
        summary["cv (%)"] = (summary["std"] / summary["mean"].abs() * 100).round(2)
        return summary.round(4)

    def categorical_summary(self) -> pd.DataFrame:
        if not self.categorical_cols:
            return pd.DataFrame()
        rows = []
        for col in self.categorical_cols:
            top_val = self.df[col].value_counts().idxmax() if not self.df[col].dropna().empty else "N/A"
            top_freq = self.df[col].value_counts().max() if not self.df[col].dropna().empty else 0
            rows.append({
                "Column": col,
                "Unique Values": self.df[col].nunique(),
                "Most Frequent": top_val,
                "Frequency": top_freq,
                "Frequency (%)": round(top_freq / len(self.df) * 100, 2),
                "Missing (%)": round(self.df[col].isnull().mean() * 100, 2),
            })
        return pd.DataFrame(rows)

    # ─────────────────────────────────────────────
    # Correlation Analysis
    # ─────────────────────────────────────────────

    def correlation_matrix(self) -> pd.DataFrame:
        if len(self.numerical_cols) < 2:
            return pd.DataFrame()
        return self.df[self.numerical_cols].corr().round(4)

    def top_correlations(self, n: int = 10) -> pd.DataFrame:
        corr = self.correlation_matrix()
        if corr.empty:
            return pd.DataFrame()
        # Unstack and filter self-correlations
        pairs = (
            corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
            .stack()
            .reset_index()
        )
        pairs.columns = ["Feature A", "Feature B", "Correlation"]
        pairs["Abs Correlation"] = pairs["Correlation"].abs()
        pairs = pairs.sort_values("Abs Correlation", ascending=False).head(n)
        return pairs.drop("Abs Correlation", axis=1).reset_index(drop=True)

    # ─────────────────────────────────────────────
    # Outlier Detection
    # ─────────────────────────────────────────────

    def detect_outliers_iqr(self) -> pd.DataFrame:
        """IQR-based outlier detection for numerical columns."""
        if self._outlier_report is not None:
            return self._outlier_report

        rows = []
        for col in self.numerical_cols:
            series = self.df[col].dropna()
            if len(series) == 0:
                continue
            Q1 = series.quantile(0.25)
            Q3 = series.quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            n_outliers = int(((series < lower) | (series > upper)).sum())
            pct = round(n_outliers / len(series) * 100, 2)
            rows.append({
                "Column": col,
                "Outlier Count": n_outliers,
                "Outlier (%)": pct,
                "Lower Bound": round(lower, 4),
                "Upper Bound": round(upper, 4),
                "IQR": round(IQR, 4),
            })
        self._outlier_report = pd.DataFrame(rows).sort_values("Outlier Count", ascending=False).reset_index(drop=True)
        return self._outlier_report

    # ─────────────────────────────────────────────
    # Smart Insights
    # ─────────────────────────────────────────────

    def data_quality_score(self) -> float:
        """
        Composite data quality score (0–100) based on:
        - Completeness (40%)
        - Outlier penalty (30%)
        - Duplicate penalty (15%)
        - Skewness penalty (15%)
        """
        # Completeness
        completeness = 1 - (self.df.isnull().sum().sum() / (self.df.shape[0] * self.df.shape[1]))

        # Outlier ratio
        outlier_df = self.detect_outliers_iqr()
        if not outlier_df.empty and len(self.numerical_cols) > 0:
            avg_outlier_pct = outlier_df["Outlier (%)"].mean() / 100
        else:
            avg_outlier_pct = 0
        outlier_score = max(0, 1 - avg_outlier_pct * 2)

        # Duplicate ratio
        dup_ratio = self.df.duplicated().sum() / len(self.df)
        dup_score = max(0, 1 - dup_ratio * 3)

        # Skewness penalty
        if self.numerical_cols:
            avg_skew = self.df[self.numerical_cols].skew().abs().mean()
            skew_score = max(0, 1 - min(avg_skew / 10, 1))
        else:
            skew_score = 1.0

        score = (completeness * 0.40 + outlier_score * 0.30 + dup_score * 0.15 + skew_score * 0.15) * 100
        return round(score, 1)

    def generate_insights(self) -> list:
        """Auto-generate list of plain-English insights."""
        insights = []

        shape = self.get_shape()
        insights.append(f"📊 Dataset has **{shape['rows']:,} rows** and **{shape['columns']} columns**.")

        # Missing values
        total_missing = self.total_missing_count()
        if total_missing > 0:
            missing_df = self.missing_value_analysis()
            worst_col = missing_df.iloc[0]["Column"]
            worst_pct = missing_df.iloc[0]["Missing (%)"]
            insights.append(f"⚠️ **{total_missing:,}** missing values detected. "
                            f"Worst column: `{worst_col}` ({worst_pct}% missing).")
        else:
            insights.append("✅ No missing values found — dataset is complete!")

        # Duplicates
        n_dups = self.df.duplicated().sum()
        if n_dups > 0:
            insights.append(f"🔁 **{n_dups:,}** duplicate rows detected ({round(n_dups/len(self.df)*100,1)}%).")
        else:
            insights.append("✅ No duplicate rows found.")

        # Correlations
        top_corr = self.top_correlations(1)
        if not top_corr.empty:
            row = top_corr.iloc[0]
            direction = "positive" if row["Correlation"] > 0 else "negative"
            insights.append(f"🔗 Strongest correlation: `{row['Feature A']}` ↔ `{row['Feature B']}` "
                            f"({direction}, r = {row['Correlation']:.3f}).")

        # Outliers
        outlier_df = self.detect_outliers_iqr()
        if not outlier_df.empty:
            worst_outlier = outlier_df.iloc[0]
            if worst_outlier["Outlier Count"] > 0:
                insights.append(f"📍 Most outlier-prone column: `{worst_outlier['Column']}` "
                                f"({worst_outlier['Outlier Count']} outliers, {worst_outlier['Outlier (%)']}%).")

        # Skewness
        if self.numerical_cols:
            skews = self.df[self.numerical_cols].skew().abs()
            most_skewed = skews.idxmax()
            skew_val = skews.max()
            if skew_val > 1:
                insights.append(f"📐 Most skewed column: `{most_skewed}` (|skew| = {skew_val:.2f}). "
                                f"Consider log-transformation.")

        # Cardinality
        if self.categorical_cols:
            high_card = [(c, self.df[c].nunique()) for c in self.categorical_cols if self.df[c].nunique() > 20]
            if high_card:
                col, n = max(high_card, key=lambda x: x[1])
                insights.append(f"🏷️ High-cardinality column: `{col}` has **{n}** unique values — "
                                f"consider grouping or encoding.")

        # Quality score
        score = self.data_quality_score()
        emoji = "🟢" if score >= 80 else "🟡" if score >= 60 else "🔴"
        insights.append(f"{emoji} Overall **Data Quality Score: {score}/100**.")

        return insights

    # ─────────────────────────────────────────────
    # Export Utilities
    # ─────────────────────────────────────────────

    def get_cleaned_df(self) -> pd.DataFrame:
        """
        Returns a cleaned version of the dataset:
        - Drops fully empty columns
        - Drops duplicate rows
        - Fills numeric NaNs with median
        - Fills categorical NaNs with mode
        """
        cleaned = self.df.copy()
        cleaned.dropna(axis=1, how="all", inplace=True)
        cleaned.drop_duplicates(inplace=True)

        for col in cleaned.select_dtypes(include=[np.number]).columns:
            cleaned[col].fillna(cleaned[col].median(), inplace=True)

        for col in cleaned.select_dtypes(include=["object"]).columns:
            if not cleaned[col].dropna().empty:
                cleaned[col].fillna(cleaned[col].mode()[0], inplace=True)

        return cleaned

    def generate_text_report(self) -> str:
        """Generate a full text summary report."""
        lines = []
        lines.append("=" * 60)
        lines.append("         SMART ANALYTICS TOOL — DATA REPORT")
        lines.append("=" * 60)

        shape = self.get_shape()
        lines.append(f"\n📐 SHAPE: {shape['rows']} rows × {shape['columns']} columns")
        lines.append(f"📊 Numerical Columns: {len(self.numerical_cols)}")
        lines.append(f"🏷️  Categorical Columns: {len(self.categorical_cols)}")
        lines.append(f"❓ Total Missing Values: {self.total_missing_count()}")
        lines.append(f"🔁 Duplicate Rows: {self.df.duplicated().sum()}")
        lines.append(f"🎯 Data Quality Score: {self.data_quality_score()}/100\n")

        lines.append("-" * 60)
        lines.append("MISSING VALUE ANALYSIS")
        lines.append("-" * 60)
        mv = self.missing_value_analysis()
        if mv.empty:
            lines.append("No missing values detected.")
        else:
            lines.append(mv.to_string(index=False))

        lines.append("\n" + "-" * 60)
        lines.append("NUMERICAL SUMMARY")
        lines.append("-" * 60)
        ns = self.numerical_summary()
        if not ns.empty:
            lines.append(ns.to_string())
        else:
            lines.append("No numerical columns.")

        lines.append("\n" + "-" * 60)
        lines.append("CATEGORICAL SUMMARY")
        lines.append("-" * 60)
        cs = self.categorical_summary()
        if not cs.empty:
            lines.append(cs.to_string(index=False))
        else:
            lines.append("No categorical columns.")

        lines.append("\n" + "-" * 60)
        lines.append("TOP CORRELATIONS")
        lines.append("-" * 60)
        tc = self.top_correlations(5)
        if not tc.empty:
            lines.append(tc.to_string(index=False))
        else:
            lines.append("Insufficient numerical columns for correlation.")

        lines.append("\n" + "-" * 60)
        lines.append("OUTLIER DETECTION (IQR Method)")
        lines.append("-" * 60)
        od = self.detect_outliers_iqr()
        if not od.empty:
            lines.append(od.to_string(index=False))
        else:
            lines.append("No outliers detected or no numerical columns.")

        lines.append("\n" + "-" * 60)
        lines.append("SMART INSIGHTS")
        lines.append("-" * 60)
        for insight in self.generate_insights():
            clean = insight.replace("**", "").replace("`", "")
            lines.append(f"  • {clean}")

        lines.append("\n" + "=" * 60)
        lines.append("         END OF REPORT — Smart Analytics Tool")
        lines.append("=" * 60)

        return "\n".join(lines)
