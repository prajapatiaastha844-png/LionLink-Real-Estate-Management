
from django.db import models


class Property(models.Model):

    PROPERTY_TYPES = [
        ('House', 'House'),
        ('Flat', 'Flat'),
        ('Plot', 'Plot'),
        ('Commercial', 'Commercial'),
    ]

    title = models.CharField(max_length=200)

    property_type = models.CharField(
        max_length=50,
        choices=PROPERTY_TYPES
    )

    location = models.CharField(max_length=200)

    price = models.DecimalField(
        max_digits=12,
        decimal_places=2
    )

    area = models.FloatField()

    bedrooms = models.PositiveIntegerField(default=0)

    bathrooms = models.PositiveIntegerField(default=0)

    description = models.TextField(blank=True)

    available = models.BooleanField(default=True)

    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.title
