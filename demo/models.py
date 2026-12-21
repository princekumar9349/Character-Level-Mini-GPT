from django.db import models


class GenerationLog(models.Model):
    """One row per 'Generate' click. This is the project's actual use of
    SQLite3: every prompt/setting/output the demo produces is persisted so
    you can show, during the viva, that generations are stored and can be
    reviewed later (e.g. via /admin/)."""

    prompt = models.TextField()
    temperature = models.FloatField()
    top_k = models.IntegerField()
    max_new_tokens = models.IntegerField()
    output = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"[{self.created_at:%Y-%m-%d %H:%M}] {self.prompt[:20]!r} -> {self.output[:30]!r}"
