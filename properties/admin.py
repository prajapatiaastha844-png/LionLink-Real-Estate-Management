from django.contrib import admin
from .models import Property


@admin.register(Property)
class PropertyAdmin(admin.ModelAdmin):

    list_display = (
        'id',
        'title',
        'property_type',
        'location',
        'price',
        'area',
        'bedrooms',
        'available',
    )

    search_fields = ('title', 'location')

    list_filter = ('property_type', 'available')