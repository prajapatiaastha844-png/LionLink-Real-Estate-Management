import csv
from decimal import Decimal
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from django.core.management import call_command
from django.test import TestCase, override_settings

from bookings.models import Booking
from brokers.models import Broker
from customers.models import Customer
from properties.models import Property


class RunAnalysisCommandTests(TestCase):
    def setUp(self):
        self.customer_1 = Customer.objects.create(
            name="Customer One",
            email="one@example.com",
            mobile="1111111111",
            city="Pune",
        )
        self.customer_2 = Customer.objects.create(
            name="Customer Two",
            email="two@example.com",
            mobile="2222222222",
            city="Mumbai",
        )
        self.broker = Broker.objects.create(
            name="Broker One",
            email="broker@example.com",
            mobile="3333333333",
            experience=5,
        )
        self.property_1 = Property.objects.create(
            title="House One",
            property_type="House",
            location="North",
            price=Decimal("200000.00"),
            area=100,
            bedrooms=2,
            bathrooms=1,
            available=True,
        )
        self.property_2 = Property.objects.create(
            title="Flat Two",
            property_type="Flat",
            location="South",
            price=Decimal("400000.00"),
            area=200,
            bedrooms=3,
            bathrooms=2,
            available=False,
        )
        Booking.objects.create(
            customer=self.customer_1,
            broker=self.broker,
            property=self.property_1,
            status="Approved",
        )
        Booking.objects.create(
            customer=self.customer_2,
            broker=self.broker,
            property=self.property_2,
            status="Pending",
        )

    def run_analysis(self, output_dir):
        with override_settings(BASE_DIR=Path(output_dir)):
            call_command("run_analysis", stdout=StringIO())
        return Path(output_dir) / "analysis_reports"

    def test_analysis_covers_entity_and_joined_relationships(self):
        with TemporaryDirectory() as temp_dir:
            output_dir = self.run_analysis(temp_dir)

            with (output_dir / "all_numerical_statistics.csv").open(
                encoding="utf-8", newline=""
            ) as file:
                numerical = list(csv.DictReader(file))
            property_price = next(
                row
                for row in numerical
                if row["Dataset"] == "Properties" and row["Variable"] == "price"
            )
            self.assertEqual(property_price["Count"], "2")
            self.assertEqual(float(property_price["Mean"]), 300000)

            with (output_dir / "categorical_numerical_relationships.csv").open(
                encoding="utf-8", newline=""
            ) as file:
                grouped = list(csv.DictReader(file))
            self.assertTrue(
                any(
                    row["Dataset"] == "Booking Relationships"
                    and row["Category Variable"] == "property_type"
                    and row["Numerical Variable"] == "property_price"
                    for row in grouped
                )
            )

            with (output_dir / "categorical_associations.csv").open(
                encoding="utf-8", newline=""
            ) as file:
                associations = list(csv.DictReader(file))
            self.assertTrue(
                any(
                    row["Dataset"] == "Booking Relationships"
                    and {row["Variable 1"], row["Variable 2"]}
                    == {"property_type", "status"}
                    for row in associations
                )
            )

            with (output_dir / "all_categorical_statistics.csv").open(
                encoding="utf-8", newline=""
            ) as file:
                frequencies = list(csv.DictReader(file))
            self.assertTrue(
                any(
                    row["Dataset"] == "Customers"
                    and row["Variable"] == "city"
                    and row["Category"] == "Pune"
                    for row in frequencies
                )
            )
            self.assertTrue(
                all("email" not in row["Variable"] for row in frequencies)
            )
            self.assertTrue((output_dir / "final_report.txt").is_file())
            self.assertTrue((output_dir / "properties_correlation_heatmap.png").is_file())

    def test_empty_database_still_produces_complete_report_files(self):
        Booking.objects.all().delete()
        Property.objects.all().delete()
        Customer.objects.all().delete()
        Broker.objects.all().delete()

        with TemporaryDirectory() as temp_dir:
            output_dir = self.run_analysis(temp_dir)
            with (output_dir / "all_numerical_statistics.csv").open(
                encoding="utf-8", newline=""
            ) as file:
                numerical = list(csv.DictReader(file))
            self.assertTrue(
                any(
                    row["Dataset"] == "Properties"
                    and row["Variable"] == "price"
                    and row["Count"] == "0"
                    and row["Missing"] == "0"
                    for row in numerical
                )
            )
            report = (output_dir / "final_report.txt").read_text(encoding="utf-8")
            self.assertIn("Total Properties: 0", report)
            self.assertIn("Booking-level joined observations: 0", report)

    def test_seeded_dataset_produces_multivariate_and_hidden_pattern_reports(self):
        call_command("seed_data", "--reset", stdout=StringIO())
        with TemporaryDirectory() as temp_dir:
            output_dir = self.run_analysis(temp_dir)

            with (output_dir / "numerical_correlations.csv").open(
                encoding="utf-8", newline=""
            ) as file:
                corrs = list(csv.DictReader(file))
            area_price = next(
                row
                for row in corrs
                if row["Dataset"] == "Properties"
                and {row["Variable 1"], row["Variable 2"]} == {"area", "price"}
            )
            self.assertGreater(float(area_price["Pearson"]), 0.4)
            self.assertLess(float(area_price["Pearson p-value"]), 0.05)
            self.assertGreater(float(area_price["Kendall"]), 0.3)
            self.assertLess(float(area_price["Kendall p-value"]), 0.05)
            self.assertNotEqual(area_price["Relationship Type"], "")
            self.assertNotEqual(area_price["Collinearity Risk"], "")

            with (output_dir / "multicollinearity_vif.csv").open(
                encoding="utf-8", newline=""
            ) as file:
                vifs = list(csv.DictReader(file))
            self.assertTrue(
                any(
                    row["Dataset"] == "Properties"
                    and row["Feature Scope"] == "All Numerical Features"
                    and row["Variable"] == "total_rooms"
                    and row["Multicollinearity Severity"] == "Severe (VIF>=10 / Exact)"
                    for row in vifs
                )
            )
            self.assertTrue(
                any(
                    row["Dataset"] == "Properties"
                    and row["Feature Scope"].startswith("Pruned Base Predictors")
                    and row["Variable"] == "area"
                    and float(row["VIF"]) < 5.0
                    for row in vifs
                )
            )

            with (output_dir / "categorical_numerical_relationships.csv").open(
                encoding="utf-8", newline=""
            ) as file:
                grouped = list(csv.DictReader(file))
            type_price = next(
                row
                for row in grouped
                if row["Dataset"] == "Properties"
                and row["Category Variable"] == "property_type"
                and row["Numerical Variable"] == "price"
            )
            self.assertNotEqual(type_price["ANOVA p-value"], "")
            self.assertNotEqual(type_price["Eta Squared"], "")

            with (output_dir / "categorical_associations.csv").open(
                encoding="utf-8", newline=""
            ) as file:
                cats = list(csv.DictReader(file))
            city_loc = next(
                row
                for row in cats
                if row["Dataset"] == "Booking Relationships"
                and {row["Variable 1"], row["Variable 2"]}
                == {"customer_city", "property_location"}
            )
            self.assertLess(float(city_loc["Chi-square p-value"]), 0.05)

            with (output_dir / "pca_components.csv").open(
                encoding="utf-8", newline=""
            ) as file:
                pca = list(csv.DictReader(file))
            self.assertGreaterEqual(len(pca), 2)

            with (output_dir / "cluster_profiles.csv").open(
                encoding="utf-8", newline=""
            ) as file:
                clusters = list(csv.DictReader(file))
            self.assertGreaterEqual(len(clusters), 2)

            with (output_dir / "ols_price_drivers.csv").open(
                encoding="utf-8", newline=""
            ) as file:
                ols = list(csv.DictReader(file))
            self.assertTrue(any(row["Term"] == "area" for row in ols))

            for expected_file in (
                "anomalies_and_outliers.csv",
                "broker_performance.csv",
                "location_property_summary.csv",
                "properties_pca_clusters.png",
                "properties_area_vs_price_scatter.png",
                "properties_price_by_type_boxplot.png",
                "booking_relationships_city_vs_location_heatmap.png",
                "properties_spearman_correlation_heatmap.png",
                "properties_kendall_correlation_heatmap.png",
                "properties_comprehensive_correlation_heatmaps.png",
                "properties_nonlinearity_gap_heatmap.png",
                "properties_vif_multicollinearity.png",
                "booking_relationships_comprehensive_correlation_heatmaps.png",
                "booking_relationships_vif_multicollinearity.png",
                "correlation_and_multicollinearity_report.txt",
                "outlier_detection_summary.csv",
                "outlier_model_impact.csv",
                "outlier_analysis_and_mitigation_report.txt",
                "properties_outlier_advanced_boxplots.png",
                "booking_relationships_outlier_advanced_boxplots.png",
                "properties_outlier_scatterplots.png",
                "properties_outlier_distribution_comparison.png",
            ):
                self.assertTrue((output_dir / expected_file).is_file(), expected_file)

            with (output_dir / "outlier_detection_summary.csv").open(
                encoding="utf-8", newline=""
            ) as file:
                out_summary = list(csv.DictReader(file))
            price_sum = next(
                row
                for row in out_summary
                if row["Dataset"] == "Properties" and row["Variable"] == "price"
            )
            self.assertGreater(int(price_sum["IQR (1.5x) Outliers"]), 0)
            self.assertGreater(int(price_sum["Modified Z (|M|>3.5) Outliers"]), 0)

            with (output_dir / "outlier_model_impact.csv").open(
                encoding="utf-8", newline=""
            ) as file:
                impact = list(csv.DictReader(file))
            self.assertEqual(len(impact), 5)
            log_row = next(r for r in impact if r["Strategy"].startswith("Log-Target OLS"))
            raw_row = next(r for r in impact if r["Strategy"].startswith("Baseline OLS"))
            self.assertGreater(float(log_row["CV R2"]), float(raw_row["CV R2"]))

