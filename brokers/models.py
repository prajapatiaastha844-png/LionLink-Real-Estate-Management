from django.db import models


class Broker(models.Model):

    name = models.CharField(max_length=100)

    email = models.EmailField(unique=True)

    mobile = models.CharField(max_length=15)

    experience = models.PositiveIntegerField(default=0)

    def __str__(self):
        return self.name