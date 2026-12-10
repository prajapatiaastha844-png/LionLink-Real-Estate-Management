from datetime import date, datetime, timedelta
from decimal import Decimal
import random

from django.core.management.base import BaseCommand
from django.db import transaction
from django.utils import timezone

from bookings.models import Booking
from brokers.models import Broker
from customers.models import Customer
from properties.models import Property


CITY_LOCATION_MAP = {
    "Mumbai": ["South Mumbai", "Bandra", "Andheri"],
    "Pune": ["Kothrud", "Hinjewadi", "Koregaon Park"],
    "Bangalore": ["Whitefield", "Indiranagar"],
    "Hyderabad": ["Banjara Hills", "Gachibowli"],
    "Delhi": ["South Delhi", "Dwarka"],
}

LOCATION_BASE_RATE = {
    "South Mumbai": 34000,
    "Bandra": 28000,
    "Andheri": 19000,
    "Koregaon Park": 13500,
    "Kothrud": 10500,
    "Hinjewadi": 8500,
    "Indiranagar": 14500,
    "Whitefield": 10000,
    "Banjara Hills": 12500,
    "Gachibowli": 9500,
    "South Delhi": 24000,
    "Dwarka": 11500,
}

TYPE_MULTIPLIER = {
    "Flat": 1.00,
    "House": 1.18,
    "Plot": 0.72,
    "Commercial": 1.38,
}

FIRST_NAMES = [
    "Aarav", "Vivaan", "Aditya", "Vihaan", "Arjun", "Reyansh", "Sai", "Krishna",
    "Ishaan", "Rohan", "Ananya", "Diya", "Aadhya", "Saanvi", "Meera", "Kavya",
    "Neha", "Priya", "Pooja", "Sneha", "Rahul", "Karan", "Vikram", "Nikhil",
    "Siddharth", "Tanvi", "Riya", "Shruti", "Amit", "Manish",
]

LAST_NAMES = [
    "Sharma", "Verma", "Patel", "Mehta", "Kulkarni", "Joshi", "Nair", "Reddy",
    "Gupta", "Singh", "Desai", "Bhat", "Iyer", "Kapoor", "Malhotra", "Choudhary",
]


class Command(BaseCommand):
    help = "Seed realistic real-estate data into LionLink for statistical analysis"

    def add_arguments(self, parser):
        parser.add_argument(
            "--reset",
            action="store_true",
            help="Delete existing domain records before seeding",
        )

    @transaction.atomic
    def handle(self, *args, **options):
        if options["reset"]:
            Booking.objects.all().delete()
            Property.objects.all().delete()
            Customer.objects.all().delete()
            Broker.objects.all().delete()
        elif (
            Property.objects.exists()
            or Customer.objects.exists()
            or Broker.objects.exists()
            or Booking.objects.exists()
        ):
            self.stdout.write(
                self.style.WARNING(
                    "Database already contains domain records. "
                    "Pass --reset to replace them."
                )
            )
            return

        rng = random.Random(42)

        # 1. Brokers (25 brokers, experience skewed 1-22 years)
        brokers = []
        for idx in range(1, 26):
            first = FIRST_NAMES[(idx * 3) % len(FIRST_NAMES)]
            last = LAST_NAMES[(idx * 5) % len(LAST_NAMES)]
            if idx <= 10:
                exp = rng.randint(1, 5)
            elif idx <= 19:
                exp = rng.randint(6, 12)
            elif idx <= 23:
                exp = rng.randint(13, 18)
            else:
                exp = rng.randint(20, 25)
            brokers.append(
                Broker(
                    name=f"{first} {last}",
                    email=f"broker{idx}@lionlink.example.com",
                    mobile=f"98{idx:02d}{rng.randint(100000, 999999)}",
                    experience=exp,
                )
            )
        brokers = Broker.objects.bulk_create(brokers)

        # 2. Customers (120 customers across 5 major cities)
        cities = ["Mumbai", "Pune", "Bangalore", "Hyderabad", "Delhi"]
        city_weights = [0.26, 0.24, 0.22, 0.15, 0.13]
        customers = []
        for idx in range(1, 121):
            first = rng.choice(FIRST_NAMES)
            last = rng.choice(LAST_NAMES)
            city = rng.choices(cities, weights=city_weights, k=1)[0]
            customers.append(
                Customer(
                    name=f"{first} {last}",
                    email=f"customer{idx}@lionlink.example.com",
                    mobile=f"97{idx:03d}{rng.randint(10000, 99999)}",
                    city=city,
                )
            )
        customers = Customer.objects.bulk_create(customers)

        # 3. Properties (180 properties with structured distributions + realistic outliers)
        locations = list(LOCATION_BASE_RATE.keys())
        prop_types = ["Flat", "House", "Plot", "Commercial"]
        prop_weights = [0.42, 0.28, 0.17, 0.13]
        properties = []
        created_dates = []
        base_dt = timezone.make_aware(datetime(2025, 1, 5, 10, 0, 0))

        for idx in range(1, 181):
            ptype = rng.choices(prop_types, weights=prop_weights, k=1)[0]
            location = rng.choice(locations)

            if ptype == "Flat":
                area = round(rng.gauss(1250, 320), 1)
                area = max(550.0, min(2600.0, area))
                bedrooms = 1 if area < 850 else (2 if area < 1250 else (3 if area < 1750 else 4))
                bathrooms = max(1, min(bedrooms, bedrooms - rng.choice([0, 0, 1])))
            elif ptype == "House":
                area = round(rng.gauss(2350, 620), 1)
                area = max(1100.0, min(4600.0, area))
                bedrooms = 2 if area < 1600 else (3 if area < 2300 else (4 if area < 3200 else 5))
                bathrooms = max(2, bedrooms - rng.choice([0, 1]))
            elif ptype == "Plot":
                area = round(rng.gauss(2800, 950), 1)
                area = max(900.0, min(6200.0, area))
                bedrooms = 0
                bathrooms = 0
            else:  # Commercial
                area = round(rng.gauss(2100, 880), 1)
                area = max(500.0, min(5500.0, area))
                bedrooms = 0
                bathrooms = rng.randint(1, 4)

            base_rate = LOCATION_BASE_RATE[location]
            multiplier = TYPE_MULTIPLIER[ptype]
            noise_factor = rng.gauss(1.0, 0.08)
            raw_price = (
                area * base_rate * multiplier * noise_factor
                + bedrooms * 450000
                + bathrooms * 180000
            )

            # Inject 5 realistic ultra-luxury / extreme outlier properties
            if idx in {17, 54, 99, 138, 172}:
                ptype = "House" if idx % 2 == 0 else "Commercial"
                location = "South Mumbai" if idx % 2 == 0 else "Bandra"
                area = round(rng.uniform(5400, 7800), 1)
                bedrooms = 6 if ptype == "House" else 0
                bathrooms = 6 if ptype == "House" else 4
                raw_price = area * LOCATION_BASE_RATE[location] * 1.55

            price = Decimal(f"{max(1500000.0, round(raw_price, -3)):.2f}")
            available = rng.random() < 0.72
            created_dt = base_dt + timedelta(days=rng.randint(0, 620))
            created_dates.append(created_dt)

            properties.append(
                Property(
                    title=f"{location} {ptype} #{idx}",
                    property_type=ptype,
                    location=location,
                    price=price,
                    area=area,
                    bedrooms=bedrooms,
                    bathrooms=bathrooms,
                    description=f"Well-located {ptype.lower()} in {location}.",
                    available=available,
                )
            )
        properties = Property.objects.bulk_create(properties)
        for prop, dt in zip(properties, created_dates):
            Property.objects.filter(pk=prop.pk).update(created_at=dt)

        # Index properties by location for realistic customer-location affinity
        props_by_location = {}
        for prop in properties:
            props_by_location.setdefault(prop.location, []).append(prop)
        prop_created_map = {
            prop.id: dt.date() for prop, dt in zip(properties, created_dates)
        }

        # 4. Bookings (320 bookings with structured patterns across customer city, broker exp, seasonality)
        bookings = []
        booking_dates = []
        for idx in range(320):
            customer = rng.choice(customers)
            # 72% chance customer chooses a property in their own city
            preferred_locs = CITY_LOCATION_MAP[customer.city]
            if rng.random() < 0.72:
                candidate_pool = [
                    p
                    for loc in preferred_locs
                    for p in props_by_location.get(loc, [])
                ]
                prop = rng.choice(candidate_pool) if candidate_pool else rng.choice(properties)
            else:
                prop = rng.choice(properties)

            # Higher-priced properties are more frequently handled by senior brokers
            if float(prop.price) > 45000000:
                broker_weights = [b.experience ** 1.4 for b in brokers]
            elif float(prop.price) > 20000000:
                broker_weights = [b.experience + 2 for b in brokers]
            else:
                broker_weights = [max(1, 22 - b.experience * 0.4) for b in brokers]
            broker = rng.choices(brokers, weights=broker_weights, k=1)[0]

            # Status depends on broker experience, property availability, and property price/type
            score = 0.0
            score += (broker.experience - 8) * 0.06
            score += 0.35 if prop.available else -0.45
            if prop.property_type in ("Flat", "House"):
                score += 0.25
            if float(prop.price) > 65000000:
                score -= 0.40

            p_complete = max(0.10, min(0.65, 0.30 + score * 0.25))
            p_approve = max(0.12, min(0.40, 0.26 + score * 0.10))
            p_reject = max(0.08, min(0.38, 0.18 - score * 0.15))
            p_pending = max(0.08, 1.0 - (p_complete + p_approve + p_reject))
            status = rng.choices(
                ["Completed", "Approved", "Rejected", "Pending"],
                weights=[p_complete, p_approve, p_reject, p_pending],
                k=1,
            )[0]

            # Seasonality: more bookings in Q4 (Oct-Dec) and Q1 (Jan-Mar)
            prop_created_date = prop_created_map.get(prop.id, date(2025, 1, 5))
            month_choices = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
            month_weights = [1.3, 1.2, 1.25, 0.85, 0.75, 0.7, 0.7, 0.8, 0.95, 1.35, 1.5, 1.45]
            year = rng.choice([2025, 2026])
            month = rng.choices(month_choices, weights=month_weights, k=1)[0]
            if year == 2026 and month > 11:
                month = rng.choice([10, 11])
            day = rng.randint(1, 28)
            b_date = max(prop_created_date, date(year, month, day))
            if b_date > date(2026, 12, 1):
                b_date = date(2026, 11, rng.randint(1, 28))
            booking_dates.append(b_date)

            bookings.append(
                Booking(
                    customer=customer,
                    broker=broker,
                    property=prop,
                    status=status,
                )
            )

        bookings = Booking.objects.bulk_create(bookings)
        for booking, b_date in zip(bookings, booking_dates):
            Booking.objects.filter(pk=booking.pk).update(booking_date=b_date)

        self.stdout.write(
            self.style.SUCCESS(
                f"Seeded {len(brokers)} brokers, {len(customers)} customers, "
                f"{len(properties)} properties, and {len(bookings)} bookings."
            )
        )
