# ---------------------------------------------------------------------------
# Hugging Face Spaces (SDK: docker) expects the app to listen on port 7860 and
# runs the container as UID 1000, so the image is built around that user.
# ---------------------------------------------------------------------------
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Spaces mounts the container as user 1000; writing as root here would leave
# files this user cannot read.
RUN useradd --create-home --uid 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user/app

# Dependencies first so Docker can cache this layer across code changes.
# requirements.txt is the RUNTIME set only -- Django, NumPy, WhiteNoise,
# gunicorn. PyTorch is not installed here at all: inference runs through
# model/numpy_gpt.py. That keeps the image around 150MB instead of ~2GB and
# the running container under 100MB of memory, which is what lets this fit a
# free tier.
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .

# Defaults cover the two hosts this is set up for; a leading dot matches
# every subdomain. Override DJANGO_ALLOWED_HOSTS in the host's dashboard if
# you deploy somewhere else or add a custom domain.
ENV DJANGO_DEBUG=0 \
    DJANGO_ALLOWED_HOSTS=".hf.space,.onrender.com,localhost,127.0.0.1" \
    DJANGO_CSRF_TRUSTED_ORIGINS="https://*.hf.space,https://*.onrender.com" \
    DJANGO_BEHIND_HTTPS=1 \
    DJANGO_EMBEDDABLE=1 \
    DJANGO_DB_PATH=/tmp/db.sqlite3 \
    PORT=7860

RUN python manage.py collectstatic --noinput

EXPOSE 7860

# --workers 1: each worker process loads its own copy of the checkpoint, and
#   one process is plenty for a demo.
# --threads 4: lets the page's panels load while a generation is in flight.
# --preload: loads the model in the master before forking, so startup cost is
#   paid once.
CMD ["sh", "-c", "python manage.py migrate --noinput && exec gunicorn webdemo.wsgi:application --bind 0.0.0.0:${PORT:-7860} --workers 1 --threads 4 --timeout 120 --preload"]
