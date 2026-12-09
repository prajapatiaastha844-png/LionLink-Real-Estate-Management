from django.db import models


class Customer(models.Model):

    name = models.CharField(max_length=100)

    email = models.EmailField(unique=True)

    mobile = models.CharField(max_length=15)

    city = models.CharField(max_length=100)

    def __str__(self):
        return self.name