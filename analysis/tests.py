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
