from django.contrib import admin
from .models import Booking


@admin.register(Booking)
class BookingAdmin(admin.ModelAdmin):

    list_display = (
        'id',
        'customer',
        'broker',
        'property',
        'booking_date',
        'status',
    )

    list_filter = ('status', 'booking_date')

    search_fields = (
        'customer__name',
        'broker__name',
        'property__title',
    )