from django.contrib import admin

from .models import GenerationLog


@admin.register(GenerationLog)
class GenerationLogAdmin(admin.ModelAdmin):
    list_display = ("created_at", "prompt", "temperature", "top_k", "max_new_tokens")
    readonly_fields = ("created_at",)
