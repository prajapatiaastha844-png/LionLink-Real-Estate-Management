import os
import re
from itertools import combinations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from django.conf import settings
from django.core.management.base import BaseCommand
from django.db.models import DecimalField, FloatField, IntegerField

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
    "Minimum",
    "25%",
    "Median",
    "75%",
    "Maximum",
    "Skewness",
    "Kurtosis",
    "IQR",
    "IQR Outliers",
]
CATEGORICAL_COLUMNS = [
    "Dataset",
    "Variable",
    "Category",
    "Frequency",
    "Percentage",
]
CORRELATION_COLUMNS = [
    "Dataset",
    "Variable 1",
    "Variable 2",
    "Pearson",
    "Spearman",
    "Observations",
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
]
CONTINGENCY_COLUMNS = [
    "Dataset",
    "Variable 1",
    "Variable 2",
    "Category 1",
    "Category 2",
    "Frequency",
    "Chi-square",
    "Cramer's V",
]
DATE_SUMMARY_COLUMNS = [
    "Dataset",
    "Variable",
    "Count",
    "Missing",
    "Minimum",
    "Maximum",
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


def _is_date_column(column):
    normalized = column.lower()
    return normalized in DATE_COLUMNS or any(
        normalized.endswith(f"_{date_column}") for date_column in DATE_COLUMNS
    )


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
    return combined


def _numerical_statistics(dataset, frame):
    rows = []
    for column in _numeric_columns(frame):
        values = frame[column].dropna()
        if values.empty:
            rows.append(
                {
                    "Dataset": dataset,
                    "Variable": column,
                    "Count": 0,
                    "Missing": int(frame[column].isna().sum()),
                    "Mean": np.nan,
                    "Standard Deviation": np.nan,
                    "Minimum": np.nan,
                    "25%": np.nan,
                    "Median": np.nan,
                    "75%": np.nan,
                    "Maximum": np.nan,
                    "Skewness": np.nan,
                    "Kurtosis": np.nan,
                    "IQR": np.nan,
                    "IQR Outliers": 0,
                }
            )
            continue
        quartiles = values.quantile([0.25, 0.5, 0.75])
        first_quartile = quartiles.loc[0.25]
        third_quartile = quartiles.loc[0.75]
        spread = third_quartile - first_quartile
        rows.append(
            {
                "Dataset": dataset,
                "Variable": column,
                "Count": int(values.count()),
                "Missing": int(frame[column].isna().sum()),
                "Mean": values.mean(),
                "Standard Deviation": values.std(),
                "Minimum": values.min(),
                "25%": first_quartile,
                "Median": quartiles.loc[0.5],
                "75%": third_quartile,
                "Maximum": values.max(),
                "Skewness": values.skew(),
                "Kurtosis": values.kurt(),
                "IQR": spread,
                "IQR Outliers": int(
                    ((values < first_quartile - 1.5 * spread)
                     | (values > third_quartile + 1.5 * spread)).sum()
                ),
            }
        )
    return rows


def _categorical_frequencies(dataset, frame):
    rows = []
    for column in _categorical_columns(frame):
        frequencies = frame[column].fillna("Missing").astype(str).value_counts(
            dropna=False
        )
        denominator = len(frame)
        for category, count in frequencies.items():
            rows.append(
                {
                    "Dataset": dataset,
                    "Variable": column,
                    "Category": category,
                    "Frequency": int(count),
                    "Percentage": (
                        float(count / denominator * 100) if denominator else 0
                    ),
                }
            )
    return rows


def _date_statistics(dataset, frame):
    summaries = []
    monthly_rows = []
    for column in frame.columns:
        if not _is_date_column(column):
            continue
        values = pd.to_datetime(frame[column], errors="coerce")
        valid = values.dropna()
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
            if values.dt.tz is not None:
                valid = valid.dt.tz_localize(None)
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


def _correlation_reports(dataset, frame):
    columns = _numeric_columns(frame)
    if len(columns) < 2:
        return [], None
    values = frame[columns]
    correlations = []
    for left, right in combinations(columns, 2):
        valid = values[[left, right]].dropna()
        if len(valid) < 2:
            continue
        variable = (
            valid[left].corr(valid[right], method="pearson")
            if valid[left].nunique() > 1 and valid[right].nunique() > 1
            else np.nan
        )
        rank_correlation = (
            valid[left].corr(valid[right], method="spearman")
            if valid[left].nunique() > 1 and valid[right].nunique() > 1
            else np.nan
        )
        correlations.append(
            {
                "Dataset": dataset,
                "Variable 1": left,
                "Variable 2": right,
                "Pearson": variable,
                "Spearman": rank_correlation,
                "Observations": len(valid),
            }
        )
    return correlations, values.corr()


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
            grouped = valid.groupby(category_column, observed=True)[
                numeric_column
            ].agg(["count", "mean", "median", "std"])
            rows.extend(
                {
                    "Dataset": dataset,
                    "Category Variable": category_column,
                    "Category": str(category),
                    "Numerical Variable": numeric_column,
                    "Count": int(stats["count"]),
                    "Mean": stats["mean"],
                    "Median": stats["median"],
                    "Standard Deviation": stats["std"],
                }
                for category, stats in grouped.iterrows()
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
        cramers_v = np.nan
        if total and table.shape[0] > 1 and table.shape[1] > 1:
            observed = table.to_numpy(dtype=float)
            expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / total
            chi_square = float(np.sum((observed - expected) ** 2 / expected))
            cramers_v = float(
                np.sqrt(chi_square / (total * min(table.shape[0] - 1,
                                                  table.shape[1] - 1)))
            )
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
                    "Cramer's V": cramers_v,
                }
            )
    return rows


def _write_rows(rows, columns, path):
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


class Command(BaseCommand):
    help = "Perform univariate and multivariate statistical analysis"

    def handle(self, *args, **kwargs):
        self.stdout.write(self.style.SUCCESS("\nStarting LionLink Statistical Analysis...\n"))
        output_dir = os.path.join(settings.BASE_DIR, "analysis_reports")
        os.makedirs(output_dir, exist_ok=True)

        datasets = {
            "Properties": _dataset_frame(Property),
            "Customers": _dataset_frame(Customer),
            "Brokers": _dataset_frame(Broker),
            "Bookings": _dataset_frame(Booking),
        }
        counts = {name: len(frame) for name, frame in datasets.items()}
        self.stdout.write("\nDATABASE SUMMARY")
        for name, count in counts.items():
            self.stdout.write(f"{name}: {count} records")
        if not any(counts.values()):
            self.stdout.write(
                self.style.WARNING(
                    "No database records are available; statistical patterns "
                    "cannot be estimated."
                )
            )

        combined = _combined_booking_frame(
            datasets["Bookings"],
            datasets["Properties"],
            datasets["Customers"],
            datasets["Brokers"],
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

        self.stdout.write(self.style.WARNING("\n\nUNIVARIATE ANALYSIS"))
        for name, frame in analysis_datasets.items():
            self.stdout.write(f"\n--- {name} ---")
            if frame.empty:
                self.stdout.write("No records available.")
            numerical_rows.extend(_numerical_statistics(name, frame))
            categorical_rows.extend(_categorical_frequencies(name, frame))
            summaries, monthly = _date_statistics(name, frame)
            date_rows.extend(summaries)
            monthly_rows.extend(monthly)

        _write_rows(
            numerical_rows,
            NUMERICAL_COLUMNS,
            os.path.join(output_dir, "all_numerical_statistics.csv"),
        )
        _write_rows(
            categorical_rows,
            CATEGORICAL_COLUMNS,
            os.path.join(output_dir, "all_categorical_statistics.csv"),
        )
        _write_rows(
            date_rows,
            DATE_SUMMARY_COLUMNS,
            os.path.join(output_dir, "date_statistics.csv"),
        )
        _write_rows(
            monthly_rows,
            ["Dataset", "Variable", "Month", "Frequency"],
            os.path.join(output_dir, "monthly_date_distribution.csv"),
        )
        generated_files = [
            "all_numerical_statistics.csv",
            "all_categorical_statistics.csv",
            "date_statistics.csv",
            "monthly_date_distribution.csv",
            "numerical_correlations.csv",
            "categorical_numerical_relationships.csv",
            "categorical_associations.csv",
        ]

        for name, frame in analysis_datasets.items():
            correlations, matrix = _correlation_reports(name, frame)
            correlation_rows.extend(correlations)
            grouped_rows.extend(_grouped_numeric_reports(name, frame))
            contingency_rows.extend(_categorical_associations(name, frame))

            correlation_plot = os.path.join(
                output_dir, f"{_safe_name(name)}_correlation_heatmap.png"
            )
            if (
                matrix is not None
                and matrix.shape[0] >= 2
                and matrix.notna().any().any()
            ):
                plt.figure(figsize=(max(8, matrix.shape[0]), 6))
                sns.heatmap(
                    matrix,
                    annot=matrix.shape[0] <= 12,
                    cmap="coolwarm",
                    center=0,
                    fmt=".2f",
                )
                plt.title(f"{name} Numerical Correlations")
                plt.tight_layout()
                plt.savefig(correlation_plot)
                plt.close()
                generated_files.append(os.path.basename(correlation_plot))
            elif os.path.isfile(correlation_plot):
                os.remove(correlation_plot)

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
                plt.figure(figsize=(8, 5))
                sns.histplot(values, kde=len(values) > 1)
                plt.title(f"{name}: {column} Distribution")
                plt.xlabel(column)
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
                plt.figure(figsize=(max(8, min(16, len(frequencies) * 0.5)), 5))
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

        _write_rows(
            correlation_rows,
            CORRELATION_COLUMNS,
            os.path.join(output_dir, "numerical_correlations.csv"),
        )
        _write_rows(
            grouped_rows,
            GROUPED_COLUMNS,
            os.path.join(output_dir, "categorical_numerical_relationships.csv"),
        )
        _write_rows(
            contingency_rows,
            CONTINGENCY_COLUMNS,
            os.path.join(output_dir, "categorical_associations.csv"),
        )

        report = [
            "LIONLINK STATISTICAL ANALYSIS REPORT",
            "",
            *(f"Total {name}: {count}" for name, count in counts.items()),
            f"Booking-level joined observations: {len(combined)}",
            "",
            "Univariate analysis:",
            "- Numerical: descriptive statistics, skewness, kurtosis, IQR outlier counts.",
            "- Categorical: complete frequency and percentage distributions.",
            "- Dates: missingness, range, and month-level observation counts.",
            "",
            "Multivariate analysis:",
            "- Pairwise Pearson and Spearman correlations for numerical variables.",
            "- Numerical summaries across categorical groups.",
            "- Categorical contingency tables with chi-square statistics and Cramer's V.",
            "- Booking-level analysis joined to property, customer, and broker attributes.",
            "- Distribution plots and numerical correlation heatmaps where data permits.",
            "",
            "Identifiers, free-text, and direct personal/contact fields are excluded "
            "from statistical summaries. Numeric foreign keys are treated as identifiers, "
            "not measurements.",
            "",
            "Output files:",
            *(f"- {filename}" for filename in sorted(set(generated_files))),
            "",
        ]
        with open(
            os.path.join(output_dir, "final_report.txt"),
            "w",
            encoding="utf-8",
        ) as report_file:
            report_file.write("\n".join(report))

        self.stdout.write(self.style.SUCCESS("\nAnalysis completed successfully!"))
        self.stdout.write(f"\nAll reports saved in: {output_dir}")
