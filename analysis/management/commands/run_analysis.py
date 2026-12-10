import os
import re
import warnings
from itertools import combinations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf
from django.conf import settings
from django.core.management.base import BaseCommand
from django.db.models import DecimalField, FloatField, IntegerField
from scipy import stats
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

from bookings.models import Booking
from brokers.models import Broker
from customers.models import Customer
from properties.models import Property


DATE_COLUMNS = {"booking_date", "created_at"}
PRIVATE_COLUMNS = {
    "description",
    "email",
    "mobile",
    "name",
    "title",
}

NUMERICAL_COLUMNS = [
    "Dataset",
    "Variable",
    "Count",
    "Missing",
    "Mean",
    "Standard Deviation",
    "Variance",
    "Minimum",
    "25%",
    "Median",
    "75%",
    "Maximum",
    "Range",
    "IQR",
    "CV (%)",
    "Skewness",
    "Kurtosis",
    "IQR Outliers",
    "Z-Score Outliers (|z|>3)",
    "Normality Test",
    "Normality p-value",
    "Distribution Shape",
]

CATEGORICAL_COLUMNS = [
    "Dataset",
    "Variable",
    "Category",
    "Frequency",
    "Percentage",
    "Unique Categories",
    "Is Mode",
    "Shannon Entropy",
]

CORRELATION_COLUMNS = [
    "Dataset",
    "Variable 1",
    "Variable 2",
    "Pearson",
    "Pearson p-value",
    "Spearman",
    "Spearman p-value",
    "Kendall",
    "Kendall p-value",
    "Spearman-Pearson Gap",
    "Relationship Type",
    "Collinearity Risk",
    "Strength",
    "Direction",
    "Significant (p<0.05)",
    "Observations",
]

VIF_COLUMNS = [
    "Dataset",
    "Feature Scope",
    "Variable",
    "VIF",
    "Tolerance (1/VIF)",
    "Multicollinearity Severity",
    "Condition Number",
    "Min Eigenvalue",
]

GROUPED_COLUMNS = [
    "Dataset",
    "Category Variable",
    "Category",
    "Numerical Variable",
    "Count",
    "Mean",
    "Median",
    "Standard Deviation",
    "Minimum",
    "Maximum",
    "IQR",
    "ANOVA F-stat",
    "ANOVA p-value",
    "Kruskal H-stat",
    "Kruskal p-value",
    "Eta Squared",
    "Significant (p<0.05)",
]

CONTINGENCY_COLUMNS = [
    "Dataset",
    "Variable 1",
    "Variable 2",
    "Category 1",
    "Category 2",
    "Frequency",
    "Chi-square",
    "Degrees of Freedom",
    "Chi-square p-value",
    "Cramer's V",
    "Significant (p<0.05)",
]

DATE_SUMMARY_COLUMNS = [
    "Dataset",
    "Variable",
    "Count",
    "Missing",
    "Minimum",
    "Maximum",
]

ANOMALY_COLUMNS = [
    "Dataset",
    "Record ID",
    "Variable",
    "Value",
    "Detection Method",
    "Details",
]

PCA_COLUMNS = [
    "Component",
    "Explained Variance Ratio",
    "Cumulative Variance Ratio",
    "Top Feature Loadings",
]

CLUSTER_COLUMNS = [
    "Cluster",
    "Count",
    "Percentage",
    "Silhouette Score",
    "Dominant Property Type",
    "Dominant Location",
    "Mean Price",
    "Median Price",
    "Mean Area",
    "Mean Price per SqFt",
    "Mean Bedrooms",
    "Mean Bathrooms",
]

OLS_COLUMNS = [
    "Term",
    "Coefficient",
    "Std Error",
    "t-stat",
    "p-value",
    "CI Lower (95%)",
    "CI Upper (95%)",
    "Significant (p<0.05)",
]

BROKER_PERF_COLUMNS = [
    "Broker ID",
    "Experience (Years)",
    "Total Bookings",
    "Completed",
    "Approved",
    "Pending",
    "Rejected",
    "Approval+Completion Rate (%)",
    "Mean Property Price",
    "Total Property Value",
]

LOCATION_SUMMARY_COLUMNS = [
    "Location",
    "Property Type",
    "Property Count",
    "Available Count",
    "Availability Rate (%)",
    "Mean Price",
    "Median Price",
    "Mean Area",
    "Mean Price per SqFt",
    "Total Bookings",
]


def _safe_name(value):
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _is_private_or_identifier(column):
    normalized = column.lower()
    return (
        normalized == "id"
        or normalized.endswith("_id")
        or normalized.rsplit("_", 1)[-1] in PRIVATE_COLUMNS
    )


def _is_date_column(column):
    normalized = column.lower()
    return normalized in DATE_COLUMNS or any(
        normalized.endswith(f"_{date_column}") for date_column in DATE_COLUMNS
    )


def _numeric_columns(frame):
    return [
        column
        for column in frame.select_dtypes(include=np.number).columns
        if not _is_private_or_identifier(column)
    ]


def _categorical_columns(frame):
    return [
        column
        for column in frame.columns
        if not _is_private_or_identifier(column)
        and not _is_date_column(column)
        and (
            pd.api.types.is_object_dtype(frame[column])
            or pd.api.types.is_string_dtype(frame[column])
            or pd.api.types.is_bool_dtype(frame[column])
            or isinstance(frame[column].dtype, pd.CategoricalDtype)
        )
    ]


def _dataset_frame(model):
    columns = [field.attname for field in model._meta.concrete_fields]
    frame = pd.DataFrame(list(model.objects.values()), columns=columns)
    for field in model._meta.concrete_fields:
        if (
            field.attname in frame.columns
            and isinstance(field, (DecimalField, FloatField, IntegerField))
        ):
            frame[field.attname] = pd.to_numeric(
                frame[field.attname], errors="coerce"
            )
    return frame


def _enrich_properties_frame(frame):
    enriched = frame.copy()
    if enriched.empty:
        enriched["price_per_sqft"] = pd.Series(dtype="float64")
        enriched["total_rooms"] = pd.Series(dtype="float64")
        return enriched

    area = pd.to_numeric(enriched["area"], errors="coerce")
    price = pd.to_numeric(enriched["price"], errors="coerce")
    enriched["price_per_sqft"] = np.where(area > 0, price / area, np.nan)
    enriched["total_rooms"] = (
        pd.to_numeric(enriched["bedrooms"], errors="coerce").fillna(0)
        + pd.to_numeric(enriched["bathrooms"], errors="coerce").fillna(0)
    )
    return enriched


def _combined_booking_frame(bookings, properties, customers, brokers):
    def related_frame(frame, foreign_key, prefix):
        related = frame.rename(columns={"id": foreign_key}).copy()
        return related.rename(
            columns={
                column: (
                    column
                    if column.startswith(f"{prefix}_")
                    else f"{prefix}_{column}"
                )
                for column in related.columns
                if column != foreign_key
            }
        )

    combined = bookings.copy()
    for frame, foreign_key, prefix in (
        (properties, "property_id", "property"),
        (customers, "customer_id", "customer"),
        (brokers, "broker_id", "broker"),
    ):
        combined = combined.merge(
            related_frame(frame, foreign_key, prefix),
            on=foreign_key,
            how="left",
        )

    if not combined.empty and "booking_date" in combined.columns and "property_created_at" in combined.columns:
        b_dt = pd.to_datetime(combined["booking_date"], errors="coerce")
        p_dt = pd.to_datetime(combined["property_created_at"], errors="coerce", utc=True)
        if b_dt.dt.tz is not None:
            b_dt = b_dt.dt.tz_convert(settings.TIME_ZONE).dt.tz_localize(None)
        if p_dt.dt.tz is not None:
            p_dt = p_dt.dt.tz_convert(settings.TIME_ZONE).dt.tz_localize(None)
        combined["booking_lead_days"] = (b_dt.dt.normalize() - p_dt.dt.normalize()).dt.days.astype(float)

    return combined


def _distribution_shape(skewness, p_value):
    if pd.isna(skewness):
        return "Insufficient Data"
    if skewness > 0.5:
        direction = "Right-skewed"
    elif skewness < -0.5:
        direction = "Left-skewed"
    else:
        direction = "Approx. Symmetric"
    if pd.notna(p_value):
        normality = "Non-normal, p<0.05" if p_value < 0.05 else "Normal, p>=0.05"
        return f"{direction} ({normality})"
    return direction


def _numerical_statistics(dataset, frame):
    rows = []
    for column in _numeric_columns(frame):
        values = frame[column].dropna()
        missing = int(frame[column].isna().sum())
        if values.empty:
            rows.append(
                {
                    "Dataset": dataset,
                    "Variable": column,
                    "Count": 0,
                    "Missing": missing,
                    "Mean": np.nan,
                    "Standard Deviation": np.nan,
                    "Variance": np.nan,
                    "Minimum": np.nan,
                    "25%": np.nan,
                    "Median": np.nan,
                    "75%": np.nan,
                    "Maximum": np.nan,
                    "Range": np.nan,
                    "IQR": np.nan,
                    "CV (%)": np.nan,
                    "Skewness": np.nan,
                    "Kurtosis": np.nan,
                    "IQR Outliers": 0,
                    "Z-Score Outliers (|z|>3)": 0,
                    "Normality Test": "N/A",
                    "Normality p-value": np.nan,
                    "Distribution Shape": "No Data",
                }
            )
            continue

        mean_val = float(values.mean())
        std_val = float(values.std())
        var_val = float(values.var())
        min_val = float(values.min())
        max_val = float(values.max())
        quartiles = values.quantile([0.25, 0.5, 0.75])
        q1 = float(quartiles.loc[0.25])
        median_val = float(quartiles.loc[0.5])
        q3 = float(quartiles.loc[0.75])
        spread = q3 - q1
        skew_val = float(values.skew()) if len(values) >= 3 else np.nan
        kurt_val = float(values.kurt()) if len(values) >= 4 else np.nan
        cv_val = (std_val / abs(mean_val) * 100.0) if pd.notna(std_val) and mean_val != 0 else np.nan

        iqr_outliers = int(((values < q1 - 1.5 * spread) | (values > q3 + 1.5 * spread)).sum())
        if pd.notna(std_val) and std_val > 0:
            z_scores = (values - mean_val) / std_val
            z_outliers = int((z_scores.abs() > 3).sum())
        else:
            z_outliers = 0

        norm_test = "N/A"
        norm_p = np.nan
        if len(values) >= 8 and values.nunique() > 1:
            if len(values) <= 5000:
                norm_test = "Shapiro-Wilk"
                _, norm_p = stats.shapiro(values)
            else:
                norm_test = "D'Agostino-Pearson"
                _, norm_p = stats.normaltest(values)
            norm_p = float(norm_p)

        rows.append(
            {
                "Dataset": dataset,
                "Variable": column,
                "Count": int(values.count()),
                "Missing": missing,
                "Mean": mean_val,
                "Standard Deviation": std_val,
                "Variance": var_val,
                "Minimum": min_val,
                "25%": q1,
                "Median": median_val,
                "75%": q3,
                "Maximum": max_val,
                "Range": max_val - min_val,
                "IQR": spread,
                "CV (%)": cv_val,
                "Skewness": skew_val,
                "Kurtosis": kurt_val,
                "IQR Outliers": iqr_outliers,
                "Z-Score Outliers (|z|>3)": z_outliers,
                "Normality Test": norm_test,
                "Normality p-value": norm_p,
                "Distribution Shape": _distribution_shape(skew_val, norm_p),
            }
        )
    return rows


def _categorical_frequencies(dataset, frame):
    rows = []
    for column in _categorical_columns(frame):
        series = frame[column].fillna("Missing").astype(str)
        frequencies = series.value_counts(dropna=False)
        denominator = len(frame)
        unique_count = int(len(frequencies))
        probs = frequencies.to_numpy(dtype=float) / denominator if denominator else np.array([])
        entropy = float(-np.sum(probs * np.log2(probs))) if len(probs) and np.all(probs > 0) else 0.0
        max_freq = int(frequencies.max()) if not frequencies.empty else 0

        for category, count in frequencies.items():
            rows.append(
                {
                    "Dataset": dataset,
                    "Variable": column,
                    "Category": category,
                    "Frequency": int(count),
                    "Percentage": float(count / denominator * 100) if denominator else 0.0,
                    "Unique Categories": unique_count,
                    "Is Mode": bool(int(count) == max_freq and max_freq > 0),
                    "Shannon Entropy": round(entropy, 4),
                }
            )
    return rows


def _date_statistics(dataset, frame):
    summaries = []
    monthly_rows = []
    for column in frame.columns:
        if not _is_date_column(column):
            continue
        values = pd.to_datetime(frame[column], errors="coerce", utc=True)
        valid = values.dropna()
        if not valid.empty:
            valid = valid.dt.tz_localize(None)
        summaries.append(
            {
                "Dataset": dataset,
                "Variable": column,
                "Count": int(valid.count()),
                "Missing": int(values.isna().sum()),
                "Minimum": valid.min() if not valid.empty else pd.NaT,
                "Maximum": valid.max() if not valid.empty else pd.NaT,
            }
        )
        if not valid.empty:
            monthly = valid.dt.to_period("M").value_counts().sort_index()
            monthly_rows.extend(
                {
                    "Dataset": dataset,
                    "Variable": column,
                    "Month": str(month),
                    "Frequency": int(count),
                }
                for month, count in monthly.items()
            )
    return summaries, monthly_rows


def _correlation_strength(r_value):
    if pd.isna(r_value):
        return "Undefined"
    magnitude = abs(r_value)
    if magnitude >= 0.7:
        return "Strong"
    if magnitude >= 0.4:
        return "Moderate"
    if magnitude >= 0.2:
        return "Weak"
    return "Negligible"


def _correlation_reports(dataset, frame):
    columns = _numeric_columns(frame)
    if len(columns) < 2:
        return [], None, None, None
    values = frame[columns]
    correlations = []
    for left, right in combinations(columns, 2):
        valid = values[[left, right]].dropna()
        if len(valid) < 2:
            continue
        can_correlate = valid[left].nunique() > 1 and valid[right].nunique() > 1
        if not can_correlate:
            pearson_r, pearson_p = np.nan, np.nan
            spearman_r, spearman_p = np.nan, np.nan
            kendall_t, kendall_p = np.nan, np.nan
        elif len(valid) >= 3:
            pearson_r, pearson_p = stats.pearsonr(valid[left], valid[right])
            spearman_r, spearman_p = stats.spearmanr(valid[left], valid[right])
            kendall_t, kendall_p = stats.kendalltau(valid[left], valid[right])
            pearson_r, pearson_p = float(pearson_r), float(pearson_p)
            spearman_r, spearman_p = float(spearman_r), float(spearman_p)
            kendall_t, kendall_p = float(kendall_t), float(kendall_p)
        else:
            pearson_r = float(valid[left].corr(valid[right], method="pearson"))
            spearman_r = float(valid[left].corr(valid[right], method="spearman"))
            kendall_t = float(valid[left].corr(valid[right], method="kendall"))
            pearson_p, spearman_p, kendall_p = np.nan, np.nan, np.nan

        ref_r = pearson_r if pd.notna(pearson_r) else spearman_r
        direction = (
            "Positive" if pd.notna(ref_r) and ref_r > 0
            else ("Negative" if pd.notna(ref_r) and ref_r < 0 else "None")
        )
        if pd.notna(pearson_r) and pd.notna(spearman_r):
            gap = float(abs(spearman_r) - abs(pearson_r))
            abs_max = max(abs(pearson_r), abs(spearman_r))
            if abs_max < 0.2:
                rel_type = "Weak / Negligible"
            elif gap >= 0.08:
                rel_type = "Non-linear Monotonic"
            elif gap <= -0.08:
                rel_type = "Outlier-Influenced Linear"
            else:
                rel_type = "Linear & Monotonic"
        else:
            gap = np.nan
            abs_max = abs(ref_r) if pd.notna(ref_r) else 0.0
            rel_type = "Undefined"

        if abs_max >= 0.85:
            collinearity = "Severe (|r|>=0.85)"
        elif abs_max >= 0.70:
            collinearity = "High (|r|>=0.70)"
        elif abs_max >= 0.50:
            collinearity = "Moderate (|r|>=0.50)"
        else:
            collinearity = "Low"

        sig_any = bool(
            (pd.notna(pearson_p) and pearson_p < 0.05)
            or (pd.notna(spearman_p) and spearman_p < 0.05)
            or (pd.notna(kendall_p) and kendall_p < 0.05)
        )
        correlations.append(
            {
                "Dataset": dataset,
                "Variable 1": left,
                "Variable 2": right,
                "Pearson": pearson_r,
                "Pearson p-value": pearson_p,
                "Spearman": spearman_r,
                "Spearman p-value": spearman_p,
                "Kendall": kendall_t,
                "Kendall p-value": kendall_p,
                "Spearman-Pearson Gap": gap,
                "Relationship Type": rel_type,
                "Collinearity Risk": collinearity,
                "Strength": _correlation_strength(ref_r),
                "Direction": direction,
                "Significant (p<0.05)": sig_any,
                "Observations": len(valid),
            }
        )
    return (
        correlations,
        values.corr(method="pearson"),
        values.corr(method="spearman"),
        values.corr(method="kendall"),
    )


def _compute_vif_scope(dataset, scope_name, frame, cols):
    rows = []
    valid_cols = [c for c in cols if c in frame.columns and frame[c].dropna().nunique() > 1]
    if len(valid_cols) < 2:
        return rows
    clean = frame[valid_cols].dropna().astype(float)
    if len(clean) <= len(valid_cols) + 1:
        return rows

    X_arr = clean.to_numpy(dtype=float)
    stds = X_arr.std(axis=0, ddof=0)
    keep_idx = [i for i, s in enumerate(stds) if s > 0]
    if len(keep_idx) < 2:
        return rows
    valid_cols = [valid_cols[i] for i in keep_idx]
    clean = clean[valid_cols]
    X_std = (clean.to_numpy(dtype=float) - clean.to_numpy(dtype=float).mean(axis=0)) / clean.to_numpy(dtype=float).std(axis=0, ddof=0)

    corr_mat = np.corrcoef(X_std, rowvar=False)
    eigvals = np.linalg.eigvalsh(corr_mat)
    min_eig = float(np.min(eigvals))
    max_eig = float(np.max(eigvals))
    cond_num = float(np.sqrt(max_eig / min_eig)) if min_eig > 1e-12 else float("inf")

    exog_df = pd.DataFrame(X_std, columns=valid_cols, index=clean.index)
    exog = add_constant(exog_df, has_constant="add")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for idx, col in enumerate(valid_cols, start=1):
            vif_val = float(variance_inflation_factor(exog.to_numpy(), idx))
            tol = 0.0 if np.isinf(vif_val) else (1.0 / vif_val if vif_val > 0 else np.nan)
            if np.isinf(vif_val) or vif_val >= 10:
                severity = "Severe (VIF>=10 / Exact)"
            elif vif_val >= 5:
                severity = "Moderate-High (5<=VIF<10)"
            else:
                severity = "Low (VIF<5)"
            rows.append(
                {
                    "Dataset": dataset,
                    "Feature Scope": scope_name,
                    "Variable": col,
                    "VIF": vif_val,
                    "Tolerance (1/VIF)": tol,
                    "Multicollinearity Severity": severity,
                    "Condition Number": cond_num,
                    "Min Eigenvalue": min_eig,
                }
            )
    return rows


def _multicollinearity_diagnostics(dataset, frame):
    all_num = _numeric_columns(frame)
    rows = _compute_vif_scope(dataset, "All Numerical Features", frame, all_num)
    if dataset == "Properties":
        pruned = ["area", "bedrooms", "bathrooms"]
        rows.extend(_compute_vif_scope(dataset, "Pruned Base Predictors (Excl. Derived Totals & Target)", frame, pruned))
    elif dataset == "Booking Relationships":
        pruned = [
            "property_area",
            "property_bedrooms",
            "property_bathrooms",
            "broker_experience",
            "booking_lead_days",
        ]
        rows.extend(_compute_vif_scope(dataset, "Pruned Base Predictors (Excl. Derived Totals & Target)", frame, pruned))
    return rows


def _save_correlation_heatmaps(dataset, pearson_mat, spearman_mat, kendall_mat, vif_rows, output_dir):
    generated = []
    safe = _safe_name(dataset)

    def _valid(mat):
        return mat is not None and mat.shape[0] >= 2 and mat.notna().any().any()

    if not _valid(pearson_mat):
        for suffix in (
            "correlation_heatmap.png",
            "spearman_correlation_heatmap.png",
            "kendall_correlation_heatmap.png",
            "comprehensive_correlation_heatmaps.png",
            "nonlinearity_gap_heatmap.png",
        ):
            p = os.path.join(output_dir, f"{safe}_{suffix}")
            if os.path.isfile(p):
                os.remove(p)
        return generated

    annot = pearson_mat.shape[0] <= 12
    # Individual Pearson, Spearman, Kendall heatmaps
    for method_label, mat, suffix in (
        ("Pearson (Linear)", pearson_mat, "correlation_heatmap.png"),
        ("Spearman (Monotonic Rank)", spearman_mat, "spearman_correlation_heatmap.png"),
        ("Kendall Tau (Ordinal Concordance)", kendall_mat, "kendall_correlation_heatmap.png"),
    ):
        if not _valid(mat):
            continue
        p = os.path.join(output_dir, f"{safe}_{suffix}")
        plt.figure(figsize=(max(8, mat.shape[0] * 1.15), max(6, mat.shape[0] * 0.85)))
        sns.heatmap(
            mat,
            annot=annot,
            cmap="coolwarm",
            center=0,
            vmin=-1,
            vmax=1,
            fmt=".2f",
            linewidths=0.4,
        )
        plt.title(f"{dataset}: {method_label} Correlation Heatmap")
        plt.xticks(rotation=35, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(p)
        plt.close()
        generated.append(os.path.basename(p))

    # Combined 3-Panel Comprehensive Correlation Heatmap
    if _valid(spearman_mat) and _valid(kendall_mat):
        n_vars = pearson_mat.shape[0]
        fig, axes = plt.subplots(1, 3, figsize=(max(18, n_vars * 2.7), max(5.5, n_vars * 0.78)))
        for ax, (title, mat) in zip(
            axes,
            [
                ("Pearson (Linear)", pearson_mat),
                ("Spearman (Monotonic)", spearman_mat),
                ("Kendall (Ordinal Tau)", kendall_mat),
            ],
        ):
            sns.heatmap(
                mat,
                ax=ax,
                annot=annot,
                cmap="coolwarm",
                center=0,
                vmin=-1,
                vmax=1,
                fmt=".2f",
                linewidths=0.35,
                cbar=ax is axes[-1],
            )
            ax.set_title(title)
            ax.tick_params(axis="x", rotation=40)
            ax.tick_params(axis="y", rotation=0)
        fig.suptitle(f"{dataset}: Comprehensive Correlation Comparison (Pearson vs Spearman vs Kendall)", fontsize=13)
        plt.tight_layout()
        p = os.path.join(output_dir, f"{safe}_comprehensive_correlation_heatmaps.png")
        plt.savefig(p)
        plt.close()
        generated.append(os.path.basename(p))

        # Non-linearity / Outlier Divergence Heatmap (|Spearman| - |Pearson|)
        gap_mat = spearman_mat.abs() - pearson_mat.abs()
        plt.figure(figsize=(max(8, n_vars * 1.15), max(6, n_vars * 0.85)))
        sns.heatmap(
            gap_mat,
            annot=annot,
            cmap="PuOr",
            center=0,
            vmin=-0.3,
            vmax=0.3,
            fmt=".2f",
            linewidths=0.4,
        )
        plt.title(f"{dataset}: Non-Linearity Gap (|Spearman| - |Pearson|)")
        plt.xticks(rotation=35, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()
        p = os.path.join(output_dir, f"{safe}_nonlinearity_gap_heatmap.png")
        plt.savefig(p)
        plt.close()
        generated.append(os.path.basename(p))

    # VIF Multicollinearity Barplot (if VIF rows computed)
    ds_vifs = [r for r in vif_rows if r["Dataset"] == dataset]
    if ds_vifs:
        vif_df = pd.DataFrame(ds_vifs)
        scopes = list(dict.fromkeys(vif_df["Feature Scope"]))
        fig, axes = plt.subplots(1, len(scopes), figsize=(7 * len(scopes), max(4.5, len(vif_df) * 0.35)))
        if len(scopes) == 1:
            axes = [axes]
        for ax, scope in zip(axes, scopes):
            sub = vif_df[vif_df["Feature Scope"] == scope].copy()
            finite_vals = sub.loc[np.isfinite(sub["VIF"]), "VIF"]
            cap = max(25.0, float(finite_vals.max()) * 1.25) if not finite_vals.empty else 25.0
            sub["VIF_plot"] = np.where(np.isinf(sub["VIF"]), cap, sub["VIF"])
            sub = sub.sort_values("VIF_plot", ascending=True)
            colors = [
                "#c0392b" if (np.isinf(v) or v >= 10) else ("#e67e22" if v >= 5 else "#2e86c1")
                for v in sub["VIF"]
            ]
            bars = ax.barh(sub["Variable"], sub["VIF_plot"], color=colors)
            ax.axvline(5, color="orange", linestyle="--", linewidth=1.2, label="VIF = 5 (Moderate)")
            ax.axvline(10, color="red", linestyle="-.", linewidth=1.2, label="VIF = 10 (Severe)")
            for bar, raw_v in zip(bars, sub["VIF"]):
                lbl = "inf (Exact)" if np.isinf(raw_v) else f"{raw_v:.2f}"
                ax.text(bar.get_width() + cap * 0.015, bar.get_y() + bar.get_height() / 2, lbl, va="center", fontsize=8)
            ax.set_xlim(0, cap * 1.22)
            ax.set_title(f"{scope}\n(Cond#={sub['Condition Number'].iloc[0]:.1f})")
            ax.set_xlabel("Variance Inflation Factor (VIF)")
            ax.legend(loc="lower right", fontsize=8)
        fig.suptitle(f"{dataset}: Multicollinearity Diagnostics (VIF)", fontsize=12)
        plt.tight_layout()
        p = os.path.join(output_dir, f"{safe}_vif_multicollinearity.png")
        plt.savefig(p)
        plt.close()
        generated.append(os.path.basename(p))

    return generated


def _grouped_numeric_reports(dataset, frame):
    rows = []
    numeric_columns = _numeric_columns(frame)
    for category_column in _categorical_columns(frame):
        if frame[category_column].nunique(dropna=False) > 50:
            continue
        for numeric_column in numeric_columns:
            valid = frame[[category_column, numeric_column]].dropna()
            if valid.empty:
                continue

            group_series = [
                grp[numeric_column].to_numpy(dtype=float)
                for _, grp in valid.groupby(category_column, observed=True)
                if len(grp) > 0
            ]
            anova_f, anova_p = np.nan, np.nan
            kruskal_h, kruskal_p = np.nan, np.nan
            eta_sq = np.nan

            if len(group_series) >= 2 and len(valid) >= 3 and valid[numeric_column].nunique() > 1:
                try:
                    f_val, p_val = stats.f_oneway(*group_series)
                    anova_f = float(f_val) if np.isfinite(f_val) else np.nan
                    anova_p = float(p_val) if np.isfinite(p_val) else np.nan
                except Exception:
                    pass
                try:
                    h_val, kp_val = stats.kruskal(*group_series)
                    kruskal_h = float(h_val) if np.isfinite(h_val) else np.nan
                    kruskal_p = float(kp_val) if np.isfinite(kp_val) else np.nan
                except Exception:
                    pass

                grand_mean = valid[numeric_column].mean()
                ss_total = float(((valid[numeric_column] - grand_mean) ** 2).sum())
                if ss_total > 0:
                    ss_between = float(
                        sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in group_series)
                    )
                    eta_sq = ss_between / ss_total

            grouped = valid.groupby(category_column, observed=True)[numeric_column].agg(
                count="count",
                mean="mean",
                median="median",
                std="std",
                min="min",
                max="max",
                q25=lambda s: s.quantile(0.25),
                q75=lambda s: s.quantile(0.75),
            )
            sig_flag = bool(
                (pd.notna(anova_p) and anova_p < 0.05)
                or (pd.notna(kruskal_p) and kruskal_p < 0.05)
            )
            for category, st in grouped.iterrows():
                rows.append(
                    {
                        "Dataset": dataset,
                        "Category Variable": category_column,
                        "Category": str(category),
                        "Numerical Variable": numeric_column,
                        "Count": int(st["count"]),
                        "Mean": float(st["mean"]),
                        "Median": float(st["median"]),
                        "Standard Deviation": float(st["std"]) if pd.notna(st["std"]) else np.nan,
                        "Minimum": float(st["min"]),
                        "Maximum": float(st["max"]),
                        "IQR": float(st["q75"] - st["q25"]),
                        "ANOVA F-stat": anova_f,
                        "ANOVA p-value": anova_p,
                        "Kruskal H-stat": kruskal_h,
                        "Kruskal p-value": kruskal_p,
                        "Eta Squared": eta_sq,
                        "Significant (p<0.05)": sig_flag,
                    }
                )
    return rows


def _categorical_associations(dataset, frame):
    rows = []
    columns = _categorical_columns(frame)
    for left, right in combinations(columns, 2):
        if (
            frame[left].nunique(dropna=False) > 50
            or frame[right].nunique(dropna=False) > 50
        ):
            continue
        left_values = frame[left].fillna("Missing").astype(str)
        right_values = frame[right].fillna("Missing").astype(str)
        table = pd.crosstab(left_values, right_values)
        total = int(table.to_numpy().sum())
        chi_square = np.nan
        chi_p = np.nan
        dof = np.nan
        cramers_v = np.nan
        if total and table.shape[0] > 1 and table.shape[1] > 1:
            chi2_val, p_val, dof_val, _ = stats.chi2_contingency(table.to_numpy(dtype=float))
            chi_square = float(chi2_val)
            chi_p = float(p_val)
            dof = int(dof_val)
            min_dim = min(table.shape[0] - 1, table.shape[1] - 1)
            cramers_v = float(np.sqrt(chi_square / (total * min_dim))) if min_dim > 0 else np.nan

        for (category_1, category_2), count in table.stack().items():
            rows.append(
                {
                    "Dataset": dataset,
                    "Variable 1": left,
                    "Variable 2": right,
                    "Category 1": category_1,
                    "Category 2": category_2,
                    "Frequency": int(count),
                    "Chi-square": chi_square,
                    "Degrees of Freedom": dof,
                    "Chi-square p-value": chi_p,
                    "Cramer's V": cramers_v,
                    "Significant (p<0.05)": bool(pd.notna(chi_p) and chi_p < 0.05),
                }
            )
    return rows


def _detect_anomalies(datasets, combined):
    rows = []
    for name in ("Properties", "Brokers"):
        frame = datasets[name]
        if frame.empty:
            continue
        for column in _numeric_columns(frame):
            series = frame[column].dropna()
            if len(series) < 4:
                continue
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr = q3 - q1
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            mean_v, std_v = series.mean(), series.std()

            for idx, val in series.items():
                rec_id = frame.loc[idx, "id"] if "id" in frame.columns else idx
                z_val = (val - mean_v) / std_v if pd.notna(std_v) and std_v > 0 else 0.0
                if val < low or val > high:
                    method = "IQR + Z-score (|z|>3)" if abs(z_val) > 3 else "IQR (1.5x)"
                    rows.append(
                        {
                            "Dataset": name,
                            "Record ID": int(rec_id),
                            "Variable": column,
                            "Value": float(val),
                            "Detection Method": method,
                            "Details": f"Outside [{low:.2f}, {high:.2f}]; z={z_val:.2f}",
                        }
                    )

    props = datasets["Properties"]
    if not props.empty:
        bad_plots = props[
            (props["property_type"] == "Plot")
            & ((props["bedrooms"] > 0) | (props["bathrooms"] > 0))
        ]
        for _, row in bad_plots.iterrows():
            rows.append(
                {
                    "Dataset": "Properties",
                    "Record ID": int(row["id"]),
                    "Variable": "bedrooms/bathrooms",
                    "Value": float(row["bedrooms"] + row["bathrooms"]),
                    "Detection Method": "Domain Rule",
                    "Details": "Plot property has non-zero bedrooms or bathrooms",
                }
            )
        non_positive = props[(props["price"] <= 0) | (props["area"] <= 0)]
        for _, row in non_positive.iterrows():
            rows.append(
                {
                    "Dataset": "Properties",
                    "Record ID": int(row["id"]),
                    "Variable": "price/area",
                    "Value": float(row["price"]),
                    "Detection Method": "Domain Rule",
                    "Details": "Non-positive price or area",
                }
            )

    if not combined.empty and "booking_lead_days" in combined.columns:
        neg_lead = combined[combined["booking_lead_days"] < 0]
        for _, row in neg_lead.iterrows():
            rows.append(
                {
                    "Dataset": "Booking Relationships",
                    "Record ID": int(row["id"]),
                    "Variable": "booking_lead_days",
                    "Value": float(row["booking_lead_days"]),
                    "Detection Method": "Temporal Rule",
                    "Details": "Booking date earlier than property created_at",
                }
            )
    return rows


def _silhouette_score(X, labels):
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2 or len(X) <= len(unique_labels):
        return np.nan
    dists = cdist(X, X, metric="euclidean")
    scores = []
    for i in range(len(X)):
        own = labels == labels[i]
        if np.sum(own) <= 1:
            scores.append(0.0)
            continue
        a_i = np.sum(dists[i, own]) / (np.sum(own) - 1)
        b_i = min(
            np.mean(dists[i, labels == lbl])
            for lbl in unique_labels
            if lbl != labels[i]
        )
        denom = max(a_i, b_i)
        scores.append((b_i - a_i) / denom if denom > 0 else 0.0)
    return float(np.mean(scores))


def _pca_and_clustering(props_frame, output_dir):
    pca_rows = []
    cluster_rows = []
    generated = []
    feature_cols = [
        "price",
        "area",
        "bedrooms",
        "bathrooms",
        "price_per_sqft",
        "total_rooms",
    ]
    if props_frame.empty or len(props_frame) < 10:
        return pca_rows, cluster_rows, generated

    clean = props_frame.dropna(subset=feature_cols).copy()
    valid_cols = [c for c in feature_cols if clean[c].nunique() > 1]
    if len(clean) < 10 or len(valid_cols) < 2:
        return pca_rows, cluster_rows, generated

    X_raw = clean[valid_cols].to_numpy(dtype=float)
    X_std = (X_raw - X_raw.mean(axis=0)) / X_raw.std(axis=0, ddof=0)

    # PCA via SVD
    u, s, vt = np.linalg.svd(X_std, full_matrices=False)
    explained = (s ** 2) / np.sum(s ** 2)
    cumulative = np.cumsum(explained)
    pcs = u * s

    for i in range(min(len(valid_cols), 4)):
        loadings = sorted(
            zip(valid_cols, vt[i]),
            key=lambda item: abs(item[1]),
            reverse=True,
        )
        top_str = "; ".join(f"{name}={val:+.2f}" for name, val in loadings[:3])
        pca_rows.append(
            {
                "Component": f"PC{i + 1}",
                "Explained Variance Ratio": round(float(explained[i]), 4),
                "Cumulative Variance Ratio": round(float(cumulative[i]), 4),
                "Top Feature Loadings": top_str,
            }
        )

    # Optimal K-Means via Silhouette Score
    rng = np.random.default_rng(42)
    best_k = 2
    best_sil = -1.0
    best_labels = None
    max_k = min(5, len(clean) - 1)
    for k in range(2, max_k + 1):
        try:
            _, labels = kmeans2(X_std, k, minit="points", iter=50, rng=rng)
            if len(np.unique(labels)) < 2:
                continue
            sil = _silhouette_score(X_std, labels)
            if pd.notna(sil) and sil > best_sil:
                best_sil = sil
                best_k = k
                best_labels = labels
        except Exception:
            continue

    if best_labels is not None:
        clean["Cluster"] = best_labels
        total_n = len(clean)
        for cluster_id, grp in clean.groupby("Cluster"):
            dom_type = grp["property_type"].mode().iloc[0] if not grp["property_type"].mode().empty else "N/A"
            dom_loc = grp["location"].mode().iloc[0] if not grp["location"].mode().empty else "N/A"
            cluster_rows.append(
                {
                    "Cluster": f"Cluster {int(cluster_id) + 1}",
                    "Count": int(len(grp)),
                    "Percentage": round(float(len(grp) / total_n * 100), 2),
                    "Silhouette Score": round(float(best_sil), 4),
                    "Dominant Property Type": dom_type,
                    "Dominant Location": dom_loc,
                    "Mean Price": round(float(grp["price"].mean()), 2),
                    "Median Price": round(float(grp["price"].median()), 2),
                    "Mean Area": round(float(grp["area"].mean()), 2),
                    "Mean Price per SqFt": round(float(grp["price_per_sqft"].mean()), 2),
                    "Mean Bedrooms": round(float(grp["bedrooms"].mean()), 2),
                    "Mean Bathrooms": round(float(grp["bathrooms"].mean()), 2),
                }
            )

        # 2D PCA & Cluster Plot
        plot_df = pd.DataFrame(
            {
                "PC1": pcs[:, 0],
                "PC2": pcs[:, 1],
                "Cluster": [f"Cluster {int(c) + 1}" for c in best_labels],
                "Property Type": clean["property_type"].values,
            }
        )
        plt.figure(figsize=(9, 6))
        sns.scatterplot(
            data=plot_df,
            x="PC1",
            y="PC2",
            hue="Cluster",
            style="Property Type",
            s=80,
            alpha=0.85,
            palette="Set2",
        )
        plt.title(
            f"Properties PCA Projection & K-Means Clusters (k={best_k}, Silhouette={best_sil:.2f})"
        )
        plt.xlabel(f"PC1 ({explained[0] * 100:.1f}% variance)")
        plt.ylabel(f"PC2 ({explained[1] * 100:.1f}% variance)")
        plt.tight_layout()
        pca_plot = os.path.join(output_dir, "properties_pca_clusters.png")
        plt.savefig(pca_plot)
        plt.close()
        generated.append(os.path.basename(pca_plot))

    return pca_rows, cluster_rows, generated


def _ols_price_model(props_frame):
    ols_rows = []
    model_meta = {}
    if props_frame.empty or len(props_frame) < 20:
        return ols_rows, model_meta
    clean = props_frame.dropna(subset=["price", "area", "bedrooms", "bathrooms", "property_type", "location"]).copy()
    clean = clean[(clean["price"] > 0) & (clean["area"] > 0)]
    if len(clean) < 20 or clean["property_type"].nunique() < 2:
        return ols_rows, model_meta

    clean["log_price"] = np.log(clean["price"])
    formula = "log_price ~ area + bedrooms + bathrooms + C(property_type) + C(location)"
    try:
        model = smf.ols(formula=formula, data=clean).fit()
    except Exception:
        return ols_rows, model_meta

    model_meta = {
        "r2": float(model.rsquared),
        "adj_r2": float(model.rsquared_adj),
        "f_stat": float(model.fvalue) if pd.notna(model.fvalue) else np.nan,
        "f_pvalue": float(model.f_pvalue) if pd.notna(model.f_pvalue) else np.nan,
        "nobs": int(model.nobs),
    }
    conf_int = model.conf_int()
    for term in model.params.index:
        p_val = float(model.pvalues[term])
        ols_rows.append(
            {
                "Term": term,
                "Coefficient": float(model.params[term]),
                "Std Error": float(model.bse[term]),
                "t-stat": float(model.tvalues[term]),
                "p-value": p_val,
                "CI Lower (95%)": float(conf_int.loc[term, 0]),
                "CI Upper (95%)": float(conf_int.loc[term, 1]),
                "Significant (p<0.05)": bool(p_val < 0.05),
            }
        )
    return ols_rows, model_meta


def _broker_and_location_summaries(props_frame, brokers_frame, combined):
    broker_rows = []
    if not combined.empty and not brokers_frame.empty:
        for _, broker in brokers_frame.iterrows():
            b_id = int(broker["id"])
            sub = combined[combined["broker_id"] == b_id]
            total = int(len(sub))
            comp = int((sub["status"] == "Completed").sum()) if total else 0
            appr = int((sub["status"] == "Approved").sum()) if total else 0
            pend = int((sub["status"] == "Pending").sum()) if total else 0
            rej = int((sub["status"] == "Rejected").sum()) if total else 0
            rate = ((comp + appr) / total * 100.0) if total else 0.0
            mean_p = float(sub["property_price"].mean()) if total and sub["property_price"].notna().any() else np.nan
            sum_p = float(sub["property_price"].sum()) if total and sub["property_price"].notna().any() else 0.0
            broker_rows.append(
                {
                    "Broker ID": b_id,
                    "Experience (Years)": int(broker["experience"]),
                    "Total Bookings": total,
                    "Completed": comp,
                    "Approved": appr,
                    "Pending": pend,
                    "Rejected": rej,
                    "Approval+Completion Rate (%)": round(rate, 2),
                    "Mean Property Price": round(mean_p, 2) if pd.notna(mean_p) else np.nan,
                    "Total Property Value": round(sum_p, 2),
                }
            )

    location_rows = []
    if not props_frame.empty:
        booking_counts = (
            combined.groupby("property_id").size().to_dict()
            if not combined.empty
            else {}
        )
        temp = props_frame.copy()
        temp["booking_count"] = temp["id"].map(booking_counts).fillna(0).astype(int)
        for (loc, ptype), grp in temp.groupby(["location", "property_type"], observed=True):
            cnt = int(len(grp))
            avail_cnt = int(grp["available"].sum())
            location_rows.append(
                {
                    "Location": loc,
                    "Property Type": ptype,
                    "Property Count": cnt,
                    "Available Count": avail_cnt,
                    "Availability Rate (%)": round(avail_cnt / cnt * 100.0, 2) if cnt else 0.0,
                    "Mean Price": round(float(grp["price"].mean()), 2),
                    "Median Price": round(float(grp["price"].median()), 2),
                    "Mean Area": round(float(grp["area"].mean()), 2),
                    "Mean Price per SqFt": round(float(grp["price_per_sqft"].mean()), 2),
                    "Total Bookings": int(grp["booking_count"].sum()),
                }
            )
    return broker_rows, location_rows


def _generate_multivariate_plots(props_frame, combined, output_dir):
    generated = []

    # 1. Area vs Price scatter colored by Property Type with trendline
    if not props_frame.empty and len(props_frame) >= 5:
        plt.figure(figsize=(9, 6))
        sns.scatterplot(
            data=props_frame,
            x="area",
            y="price",
            hue="property_type",
            size="bedrooms",
            sizes=(40, 220),
            alpha=0.8,
        )
        sns.regplot(
            data=props_frame,
            x="area",
            y="price",
            scatter=False,
            color="black",
            line_kws={"linestyle": "--", "linewidth": 1.5, "label": "Overall Trend"},
        )
        plt.title("Properties: Area vs Price by Property Type")
        plt.xlabel("Area (sq ft)")
        plt.ylabel("Price")
        plt.tight_layout()
        p = os.path.join(output_dir, "properties_area_vs_price_scatter.png")
        plt.savefig(p)
        plt.close()
        generated.append(os.path.basename(p))

        # 2. Price & Price per SqFt by Property Type
        if props_frame["property_type"].nunique() >= 2:
            fig, axes = plt.subplots(1, 2, figsize=(13, 5))
            sns.boxplot(data=props_frame, x="property_type", y="price", ax=axes[0], palette="Set2", hue="property_type", legend=False)
            axes[0].set_title("Price Distribution by Property Type")
            axes[0].set_xlabel("Property Type")
            axes[0].set_ylabel("Price")

            sns.boxplot(data=props_frame, x="property_type", y="price_per_sqft", ax=axes[1], palette="Set2", hue="property_type", legend=False)
            axes[1].set_title("Price per SqFt by Property Type")
            axes[1].set_xlabel("Property Type")
            axes[1].set_ylabel("Price per SqFt")
            plt.tight_layout()
            p = os.path.join(output_dir, "properties_price_by_type_boxplot.png")
            plt.savefig(p)
            plt.close()
            generated.append(os.path.basename(p))

        # 3. Price by Location
        if props_frame["location"].nunique() >= 2:
            order = (
                props_frame.groupby("location")["price"]
                .median()
                .sort_values(ascending=False)
                .index
            )
            plt.figure(figsize=(11, 6))
            sns.boxplot(
                data=props_frame,
                x="location",
                y="price",
                order=order,
                palette="viridis",
                hue="location",
                legend=False,
            )
            plt.title("Property Price Distribution Across Locations (Sorted by Median)")
            plt.xlabel("Location")
            plt.ylabel("Price")
            plt.xticks(rotation=35, ha="right")
            plt.tight_layout()
            p = os.path.join(output_dir, "properties_price_by_location_boxplot.png")
            plt.savefig(p)
            plt.close()
            generated.append(os.path.basename(p))

    if not combined.empty and len(combined) >= 5:
        # 4. Property Type vs Booking Status (normalized stacked bar)
        if combined["property_type"].nunique() >= 2 and combined["status"].nunique() >= 2:
            ct = pd.crosstab(combined["property_type"], combined["status"], normalize="index") * 100
            ax = ct.plot(kind="bar", stacked=True, figsize=(9, 5), colormap="Set2")
            ax.set_title("Booking Status Composition (%) by Property Type")
            ax.set_xlabel("Property Type")
            ax.set_ylabel("Percentage (%)")
            ax.legend(title="Booking Status", bbox_to_anchor=(1.02, 1), loc="upper left")
            plt.xticks(rotation=0)
            plt.tight_layout()
            p = os.path.join(output_dir, "booking_relationships_status_by_type.png")
            plt.savefig(p)
            plt.close()
            generated.append(os.path.basename(p))

        # 5. Broker Experience vs Booking Status
        if combined["status"].nunique() >= 2 and combined["broker_experience"].notna().any():
            plt.figure(figsize=(8, 5))
            sns.boxplot(
                data=combined,
                x="status",
                y="broker_experience",
                palette="coolwarm",
                hue="status",
                legend=False,
            )
            plt.title("Broker Experience (Years) vs Booking Status")
            plt.xlabel("Booking Status")
            plt.ylabel("Broker Experience (Years)")
            plt.tight_layout()
            p = os.path.join(output_dir, "booking_relationships_broker_exp_vs_status.png")
            plt.savefig(p)
            plt.close()
            generated.append(os.path.basename(p))

        # 6. Customer City vs Property Location Heatmap
        if combined["customer_city"].nunique() >= 2 and combined["property_location"].nunique() >= 2:
            ct_loc = pd.crosstab(combined["customer_city"], combined["property_location"])
            plt.figure(figsize=(12, 5))
            sns.heatmap(ct_loc, annot=True, fmt="d", cmap="YlGnBu")
            plt.title("Customer City vs Property Location Contingency Heatmap")
            plt.xlabel("Property Location")
            plt.ylabel("Customer City")
            plt.xticks(rotation=35, ha="right")
            plt.tight_layout()
            p = os.path.join(output_dir, "booking_relationships_city_vs_location_heatmap.png")
            plt.savefig(p)
            plt.close()
            generated.append(os.path.basename(p))

        # 7. Monthly Booking Trend by Status
        dates = pd.to_datetime(combined["booking_date"], errors="coerce")
        if dates.notna().sum() >= 3:
            trend = (
                combined.assign(month=dates.dt.to_period("M").astype(str))
                .groupby(["month", "status"])
                .size()
                .unstack(fill_value=0)
                .sort_index()
            )
            if len(trend) >= 2:
                ax = trend.plot(kind="line", marker="o", figsize=(11, 5))
                ax.set_title("Monthly Booking Volume Trend by Status")
                ax.set_xlabel("Month")
                ax.set_ylabel("Bookings")
                plt.xticks(rotation=45, ha="right")
                plt.tight_layout()
                p = os.path.join(output_dir, "booking_relationships_monthly_trend.png")
                plt.savefig(p)
                plt.close()
                generated.append(os.path.basename(p))

    return generated


def _write_rows(rows, columns, path):
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


class Command(BaseCommand):
    help = "Perform in-depth univariate and multivariate statistical analysis"

    def handle(self, *args, **kwargs):
        self.stdout.write(self.style.SUCCESS("\nStarting LionLink In-Depth Statistical Analysis...\n"))
        output_dir = os.path.join(settings.BASE_DIR, "analysis_reports")
        os.makedirs(output_dir, exist_ok=True)

        props_frame = _enrich_properties_frame(_dataset_frame(Property))
        customers_frame = _dataset_frame(Customer)
        brokers_frame = _dataset_frame(Broker)
        bookings_frame = _dataset_frame(Booking)

        datasets = {
            "Properties": props_frame,
            "Customers": customers_frame,
            "Brokers": brokers_frame,
            "Bookings": bookings_frame,
        }
        counts = {name: len(frame) for name, frame in datasets.items()}

        self.stdout.write("DATABASE SUMMARY")
        for name, count in counts.items():
            self.stdout.write(f"  {name}: {count} records")
        if not any(counts.values()):
            self.stdout.write(
                self.style.WARNING(
                    "No database records are available; statistical patterns "
                    "cannot be estimated."
                )
            )

        combined = _combined_booking_frame(
            bookings_frame,
            props_frame,
            customers_frame,
            brokers_frame,
        )
        analysis_datasets = dict(datasets)
        if not combined.empty:
            analysis_datasets["Booking Relationships"] = combined

        numerical_rows = []
        categorical_rows = []
        correlation_rows = []
        grouped_rows = []
        contingency_rows = []
        date_rows = []
        monthly_rows = []

        self.stdout.write(self.style.WARNING("\nUNIVARIATE ANALYSIS"))
        for name, frame in analysis_datasets.items():
            self.stdout.write(f"\n--- {name} (n={len(frame)}) ---")
            if frame.empty:
                self.stdout.write("  No records available.")
            num_stats = _numerical_statistics(name, frame)
            cat_stats = _categorical_frequencies(name, frame)
            numerical_rows.extend(num_stats)
            categorical_rows.extend(cat_stats)
            summaries, monthly = _date_statistics(name, frame)
            date_rows.extend(summaries)
            monthly_rows.extend(monthly)

            for r in num_stats:
                if r["Count"] > 0:
                    self.stdout.write(
                        f"  [Num] {r['Variable']}: mean={r['Mean']:.2f}, "
                        f"median={r['Median']:.2f}, std={r['Standard Deviation']:.2f}, "
                        f"skew={r['Skewness']:.2f}, IQR_outliers={r['IQR Outliers']}, "
                        f"shape={r['Distribution Shape']}"
                    )
            seen_vars = set()
            for r in cat_stats:
                if r["Variable"] not in seen_vars and r["Is Mode"]:
                    seen_vars.add(r["Variable"])
                    self.stdout.write(
                        f"  [Cat] {r['Variable']}: {r['Unique Categories']} categories, "
                        f"mode='{r['Category']}' ({r['Frequency']}, {r['Percentage']:.1f}%), "
                        f"entropy={r['Shannon Entropy']:.2f} bits"
                    )

        generated_files = [
            "all_numerical_statistics.csv",
            "all_categorical_statistics.csv",
            "date_statistics.csv",
            "monthly_date_distribution.csv",
            "numerical_correlations.csv",
            "multicollinearity_vif.csv",
            "categorical_numerical_relationships.csv",
            "categorical_associations.csv",
            "anomalies_and_outliers.csv",
            "pca_components.csv",
            "cluster_profiles.csv",
            "ols_price_drivers.csv",
            "broker_performance.csv",
            "location_property_summary.csv",
            "correlation_and_multicollinearity_report.txt",
        ]

        vif_rows = []
        for name, frame in analysis_datasets.items():
            correlations, p_mat, s_mat, k_mat = _correlation_reports(name, frame)
            correlation_rows.extend(correlations)
            ds_vifs = _multicollinearity_diagnostics(name, frame)
            vif_rows.extend(ds_vifs)
            grouped_rows.extend(_grouped_numeric_reports(name, frame))
            contingency_rows.extend(_categorical_associations(name, frame))

            generated_files.extend(
                _save_correlation_heatmaps(name, p_mat, s_mat, k_mat, ds_vifs, output_dir)
            )

            for column in _numeric_columns(frame):
                values = frame[column].dropna()
                distribution_plot = os.path.join(
                    output_dir,
                    f"{_safe_name(name)}_{_safe_name(column)}_distribution.png",
                )
                if values.empty:
                    if os.path.isfile(distribution_plot):
                        os.remove(distribution_plot)
                    continue
                fig, (ax_box, ax_hist) = plt.subplots(
                    2,
                    1,
                    sharex=True,
                    figsize=(8, 5.5),
                    gridspec_kw={"height_ratios": (0.22, 0.78)},
                )
                sns.boxplot(x=values, ax=ax_box, color="lightsteelblue")
                ax_box.set(xlabel="", title=f"{name}: {column} Distribution & Outliers")
                sns.histplot(values, kde=len(values) > 1 and values.nunique() > 1, ax=ax_hist, color="steelblue")
                ax_hist.axvline(values.mean(), color="crimson", linestyle="--", linewidth=1.2, label=f"Mean: {values.mean():.2f}")
                ax_hist.axvline(values.median(), color="darkgreen", linestyle=":", linewidth=1.4, label=f"Median: {values.median():.2f}")
                ax_hist.set_xlabel(column)
                ax_hist.legend()
                plt.tight_layout()
                plt.savefig(distribution_plot)
                plt.close()
                generated_files.append(os.path.basename(distribution_plot))

            for column in _categorical_columns(frame):
                frequencies = frame[column].fillna("Missing").astype(str).value_counts()
                frequency_plot = os.path.join(
                    output_dir,
                    f"{_safe_name(name)}_{_safe_name(column)}_frequency.png",
                )
                if frequencies.empty:
                    if os.path.isfile(frequency_plot):
                        os.remove(frequency_plot)
                    continue
                plt.figure(figsize=(max(8, min(16, len(frequencies) * 0.55)), 5))
                sns.barplot(
                    x=frequencies.index[:20],
                    y=frequencies.values[:20],
                    color="steelblue",
                )
                plt.title(f"{name}: {column} Frequencies (top 20)")
                plt.xlabel(column)
                plt.ylabel("Count")
                plt.xticks(rotation=45, ha="right")
                plt.tight_layout()
                plt.savefig(frequency_plot)
                plt.close()
                generated_files.append(os.path.basename(frequency_plot))

        anomaly_rows = _detect_anomalies(datasets, combined)
        pca_rows, cluster_rows, cluster_plots = _pca_and_clustering(props_frame, output_dir)
        ols_rows, ols_meta = _ols_price_model(props_frame)
        broker_rows, location_rows = _broker_and_location_summaries(
            props_frame, brokers_frame, combined
        )
        mv_plots = _generate_multivariate_plots(props_frame, combined, output_dir)
        generated_files.extend(cluster_plots)
        generated_files.extend(mv_plots)

        # Write all CSV reports
        _write_rows(numerical_rows, NUMERICAL_COLUMNS, os.path.join(output_dir, "all_numerical_statistics.csv"))
        _write_rows(categorical_rows, CATEGORICAL_COLUMNS, os.path.join(output_dir, "all_categorical_statistics.csv"))
        _write_rows(date_rows, DATE_SUMMARY_COLUMNS, os.path.join(output_dir, "date_statistics.csv"))
        _write_rows(monthly_rows, ["Dataset", "Variable", "Month", "Frequency"], os.path.join(output_dir, "monthly_date_distribution.csv"))
        _write_rows(correlation_rows, CORRELATION_COLUMNS, os.path.join(output_dir, "numerical_correlations.csv"))
        _write_rows(vif_rows, VIF_COLUMNS, os.path.join(output_dir, "multicollinearity_vif.csv"))
        _write_rows(grouped_rows, GROUPED_COLUMNS, os.path.join(output_dir, "categorical_numerical_relationships.csv"))
        _write_rows(contingency_rows, CONTINGENCY_COLUMNS, os.path.join(output_dir, "categorical_associations.csv"))
        _write_rows(anomaly_rows, ANOMALY_COLUMNS, os.path.join(output_dir, "anomalies_and_outliers.csv"))
        _write_rows(pca_rows, PCA_COLUMNS, os.path.join(output_dir, "pca_components.csv"))
        _write_rows(cluster_rows, CLUSTER_COLUMNS, os.path.join(output_dir, "cluster_profiles.csv"))
        _write_rows(ols_rows, OLS_COLUMNS, os.path.join(output_dir, "ols_price_drivers.csv"))
        _write_rows(broker_rows, BROKER_PERF_COLUMNS, os.path.join(output_dir, "broker_performance.csv"))
        _write_rows(location_rows, LOCATION_SUMMARY_COLUMNS, os.path.join(output_dir, "location_property_summary.csv"))

        # Console summary of multivariate insights
        self.stdout.write(self.style.WARNING("\nCORRELATION HEATMAPS, NON-LINEARITY & MULTICOLLINEARITY"))
        sig_corrs = [
            c for c in correlation_rows
            if c["Significant (p<0.05)"] and (
                abs(c["Pearson"]) >= 0.2 or abs(c["Spearman"]) >= 0.2 or abs(c["Kendall"]) >= 0.15
            )
        ]
        sig_corrs.sort(key=lambda x: max(abs(x["Pearson"]), abs(x["Spearman"])), reverse=True)
        for c in sig_corrs[:10]:
            self.stdout.write(
                f"  [Corr] {c['Dataset']}: {c['Variable 1']} vs {c['Variable 2']} -> "
                f"Pearson r={c['Pearson']:.3f} (p={c['Pearson p-value']:.2e}), "
                f"Spearman rho={c['Spearman']:.3f}, Kendall tau={c['Kendall']:.3f} "
                f"[{c['Relationship Type']} | Collinearity: {c['Collinearity Risk']}]"
            )

        divergent = [
            c for c in correlation_rows
            if pd.notna(c["Spearman-Pearson Gap"]) and abs(c["Spearman-Pearson Gap"]) >= 0.08
        ]
        divergent.sort(key=lambda x: abs(x["Spearman-Pearson Gap"]), reverse=True)
        for c in divergent[:6]:
            self.stdout.write(
                f"  [Gap] {c['Dataset']}: {c['Variable 1']} vs {c['Variable 2']} -> "
                f"|Spearman|-|Pearson|={c['Spearman-Pearson Gap']:+.3f} "
                f"({c['Relationship Type']})"
            )

        for ds_name in ("Properties", "Booking Relationships"):
            ds_v = [v for v in vif_rows if v["Dataset"] == ds_name]
            for scope in dict.fromkeys(v["Feature Scope"] for v in ds_v):
                sub_v = [v for v in ds_v if v["Feature Scope"] == scope]
                cond_n = sub_v[0]["Condition Number"]
                min_e = sub_v[0]["Min Eigenvalue"]
                severe = [v["Variable"] for v in sub_v if np.isinf(v["VIF"]) or v["VIF"] >= 10]
                mod = [v["Variable"] for v in sub_v if not np.isinf(v["VIF"]) and 5 <= v["VIF"] < 10]
                self.stdout.write(
                    f"  [VIF] {ds_name} ({scope}): Cond#={cond_n:.2f}, MinEig={min_e:.4f} | "
                    f"Severe(>=10)={severe or 'None'}, Mod(5-10)={mod or 'None'}"
                )

        # Build dedicated correlation_and_multicollinearity_report.txt
        corr_report_lines = [
            "LIONLINK CORRELATION & MULTICOLLINEARITY INTERPRETATION REPORT",
            "=" * 64,
            "",
            "1. Correlation Methods Used:",
            "- Pearson r: Measures linear association (sensitive to extreme values/outliers).",
            "- Spearman rho: Rank-based monotonic association (captures non-linear monotonic curves).",
            "- Kendall tau: Pairwise concordance/discordance measure (robust to ties in discrete counts like bedrooms/bathrooms/experience).",
            "",
            "2. Linear vs Non-Linear & Outlier-Influenced Pairs:",
        ]
        if not correlation_rows:
            corr_report_lines.append("- No numerical pairs available.")
        else:
            for c in sig_corrs[:12]:
                corr_report_lines.append(
                    f"- {c['Dataset']} | {c['Variable 1']} vs {c['Variable 2']}: "
                    f"r={c['Pearson']:.3f} (p={c['Pearson p-value']:.2e}), "
                    f"rho={c['Spearman']:.3f} (p={c['Spearman p-value']:.2e}), "
                    f"tau={c['Kendall']:.3f} (p={c['Kendall p-value']:.2e}) | "
                    f"Gap={c['Spearman-Pearson Gap']:+.3f} -> {c['Relationship Type']}"
                )
            if divergent:
                corr_report_lines.append("")
                corr_report_lines.append("Notable Non-Linear / Outlier-Driven Divergences (| |rho| - |r| | >= 0.08):")
                for c in divergent[:8]:
                    corr_report_lines.append(
                        f"- {c['Dataset']} ({c['Variable 1']} vs {c['Variable 2']}): "
                        f"r={c['Pearson']:.3f}, rho={c['Spearman']:.3f}, tau={c['Kendall']:.3f}, "
                        f"Gap={c['Spearman-Pearson Gap']:+.3f} [{c['Relationship Type']}]"
                    )

        corr_report_lines.extend(["", "3. Multicollinearity Diagnostics (VIF, Tolerance & Condition Number):"])
        if not vif_rows:
            corr_report_lines.append("- Insufficient observations or predictors to compute VIF.")
        else:
            for ds_name in dict.fromkeys(v["Dataset"] for v in vif_rows):
                ds_v = [v for v in vif_rows if v["Dataset"] == ds_name]
                for scope in dict.fromkeys(v["Feature Scope"] for v in ds_v):
                    sub_v = [v for v in ds_v if v["Feature Scope"] == scope]
                    corr_report_lines.append(
                        f"- {ds_name} — {scope} (Condition Number={sub_v[0]['Condition Number']:.2f}, "
                        f"Min Eigenvalue={sub_v[0]['Min Eigenvalue']:.6f}):"
                    )
                    for v in sub_v:
                        vif_str = "inf" if np.isinf(v["VIF"]) else f"{v['VIF']:.3f}"
                        corr_report_lines.append(
                            f"  * {v['Variable']}: VIF={vif_str}, Tolerance={v['Tolerance (1/VIF)']:.4f} "
                            f"[{v['Multicollinearity Severity']}]"
                        )

        with open(
            os.path.join(output_dir, "correlation_and_multicollinearity_report.txt"),
            "w",
            encoding="utf-8",
        ) as corr_file:
            corr_file.write("\n".join(corr_report_lines) + "\n")

        self.stdout.write(self.style.WARNING("\nOTHER MULTIVARIATE & HIDDEN PATTERN FINDINGS"))

        sig_grouped_seen = set()
        sig_grouped = []
        for g in grouped_rows:
            key = (g["Dataset"], g["Category Variable"], g["Numerical Variable"])
            if key not in sig_grouped_seen and g["Significant (p<0.05)"]:
                sig_grouped_seen.add(key)
                sig_grouped.append(g)
        sig_grouped.sort(key=lambda x: x["Eta Squared"] if pd.notna(x["Eta Squared"]) else 0, reverse=True)
        for g in sig_grouped[:8]:
            self.stdout.write(
                f"  [Cat-Num] {g['Dataset']}: {g['Category Variable']} -> {g['Numerical Variable']} | "
                f"ANOVA F={g['ANOVA F-stat']:.2f} (p={g['ANOVA p-value']:.2e}), "
                f"Kruskal H={g['Kruskal H-stat']:.2f} (p={g['Kruskal p-value']:.2e}), "
                f"Eta^2={g['Eta Squared']:.3f}"
            )

        sig_cat_seen = set()
        sig_cats = []
        for a in contingency_rows:
            key = (a["Dataset"], a["Variable 1"], a["Variable 2"])
            if key not in sig_cat_seen and a["Significant (p<0.05)"]:
                sig_cat_seen.add(key)
                sig_cats.append(a)
        sig_cats.sort(key=lambda x: x["Cramer's V"] if pd.notna(x["Cramer's V"]) else 0, reverse=True)
        for a in sig_cats[:8]:
            self.stdout.write(
                f"  [Cat-Cat] {a['Dataset']}: {a['Variable 1']} vs {a['Variable 2']} -> "
                f"Chi2={a['Chi-square']:.2f} (dof={a['Degrees of Freedom']}, "
                f"p={a['Chi-square p-value']:.2e}), Cramer's V={a['Cramer\'s V']:.3f}"
            )

        if ols_meta:
            self.stdout.write(
                f"  [OLS log(price)] n={ols_meta['nobs']}, R2={ols_meta['r2']:.4f}, "
                f"Adj R2={ols_meta['adj_r2']:.4f}, F={ols_meta['f_stat']:.2f} (p={ols_meta['f_pvalue']:.2e})"
            )
        if cluster_rows:
            self.stdout.write(
                f"  [Clustering] {len(cluster_rows)} property clusters identified "
                f"(Silhouette={cluster_rows[0]['Silhouette Score']:.3f})"
            )
        self.stdout.write(f"  [Anomalies] {len(anomaly_rows)} statistical/domain anomalies flagged")

        # Build detailed final_report.txt
        report = [
            "LIONLINK IN-DEPTH STATISTICAL ANALYSIS REPORT",
            "=" * 55,
            "",
            *(f"Total {name}: {count}" for name, count in counts.items()),
            f"Booking-level joined observations: {len(combined)}",
            "",
            "1. Univariate analysis:",
            "- Numerical: count, missingness, mean, std, variance, quartiles, range, IQR, CV%, skewness, kurtosis, IQR & Z-score outliers, Shapiro-Wilk/D'Agostino normality tests.",
            "- Categorical: frequency, percentage, unique categories, mode indicator, Shannon entropy (bits).",
            "- Dates: missingness, date span, and monthly frequency distributions.",
            "",
            "2. Multivariate & Hidden Pattern analysis:",
            "- Numerical vs Numerical: Pearson, Spearman & Kendall correlations with p-values, non-linearity gaps, heatmaps, and VIF multicollinearity diagnostics.",
            "- Categorical vs Numerical: Group summaries, One-Way ANOVA (F, p), Kruskal-Wallis (H, p), and Eta-squared effect sizes.",
            "- Categorical vs Categorical: Contingency tables, Chi-square test (chi2, dof, p-value), and Cramer's V.",
            "- Hidden Patterns: PCA dimensionality reduction, K-Means clustering (silhouette-selected), OLS log(price) regression drivers, broker conversion profiling, and anomaly detection.",
            "",
            "3. Key Statistical Findings:",
        ]

        if not sig_corrs and not sig_grouped and not sig_cats and not ols_meta:
            report.append("- Insufficient observations in the current database to detect statistically significant multivariate patterns.")
        else:
            if sig_corrs:
                report.append("- Strongest Significant Numerical Correlations:")
                for c in sig_corrs[:6]:
                    report.append(
                        f"  * {c['Dataset']} ({c['Variable 1']} vs {c['Variable 2']}): "
                        f"r={c['Pearson']:.3f} (p={c['Pearson p-value']:.2e}), "
                        f"rho={c['Spearman']:.3f}, tau={c['Kendall']:.3f} [{c['Relationship Type']}]"
                    )
            if vif_rows:
                report.append("- Multicollinearity Diagnostics (VIF):")
                for ds_name in dict.fromkeys(v["Dataset"] for v in vif_rows):
                    ds_v = [v for v in vif_rows if v["Dataset"] == ds_name]
                    for scope in dict.fromkeys(v["Feature Scope"] for v in ds_v):
                        sub_v = [v for v in ds_v if v["Feature Scope"] == scope]
                        severe = [v["Variable"] for v in sub_v if np.isinf(v["VIF"]) or v["VIF"] >= 10]
                        report.append(
                            f"  * {ds_name} ({scope}): Cond#={sub_v[0]['Condition Number']:.2f}, "
                            f"Severe VIF>=10={severe or 'None'}"
                        )
            if sig_grouped:
                report.append("- Significant Categorical -> Numerical Relationships:")
                for g in sig_grouped[:6]:
                    report.append(
                        f"  * {g['Dataset']} ({g['Category Variable']} -> {g['Numerical Variable']}): "
                        f"ANOVA F={g['ANOVA F-stat']:.2f} (p={g['ANOVA p-value']:.2e}), "
                        f"Kruskal H={g['Kruskal H-stat']:.2f}, Eta^2={g['Eta Squared']:.3f}"
                    )
            if sig_cats:
                report.append("- Significant Categorical <-> Categorical Associations:")
                for a in sig_cats[:6]:
                    report.append(
                        f"  * {a['Dataset']} ({a['Variable 1']} vs {a['Variable 2']}): "
                        f"Chi2={a['Chi-square']:.2f} (p={a['Chi-square p-value']:.2e}), "
                        f"Cramer's V={a['Cramer\'s V']:.3f}"
                    )
            if ols_meta:
                report.append(
                    f"- Price Drivers OLS Regression (log_price): R^2={ols_meta['r2']:.4f}, "
                    f"Adj R^2={ols_meta['adj_r2']:.4f}, F={ols_meta['f_stat']:.2f} (p={ols_meta['f_pvalue']:.2e})"
                )
            if pca_rows:
                report.append("- PCA Variance Explained:")
                for p_row in pca_rows:
                    report.append(
                        f"  * {p_row['Component']}: {p_row['Explained Variance Ratio']*100:.1f}% "
                        f"(Cumulative {p_row['Cumulative Variance Ratio']*100:.1f}%) | {p_row['Top Feature Loadings']}"
                    )
            if cluster_rows:
                report.append(f"- K-Means Property Clusters (Silhouette={cluster_rows[0]['Silhouette Score']:.3f}):")
                for cl in cluster_rows:
                    report.append(
                        f"  * {cl['Cluster']} (n={cl['Count']}, {cl['Percentage']}%): "
                        f"Dominant={cl['Dominant Property Type']} in {cl['Dominant Location']}, "
                        f"Mean Price={cl['Mean Price']:,.0f}, Mean Area={cl['Mean Area']:.0f} sqft"
                    )
            report.append(f"- Anomalies & Domain Rule Flags Detected: {len(anomaly_rows)}")

        report.extend(
            [
                "",
                "Identifiers, free-text, and direct personal/contact fields are excluded "
                "from statistical summaries. Numeric foreign keys are treated as identifiers, "
                "not measurements.",
                "",
                "Output files:",
                *(f"- {filename}" for filename in sorted(set(generated_files))),
                "",
            ]
        )

        with open(
            os.path.join(output_dir, "final_report.txt"),
            "w",
            encoding="utf-8",
        ) as report_file:
            report_file.write("\n".join(report))

        self.stdout.write(self.style.SUCCESS("\nAnalysis completed successfully!"))
        self.stdout.write(f"All reports saved in: {output_dir}\n")
