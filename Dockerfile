FROM python:3.11-slim

# Required for smoother Hugging Face Spaces Docker behavior and non-root execution.
RUN useradd -m -u 1000 user

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOST=0.0.0.0 \
    PORT=7860

WORKDIR /app

COPY --chown=user:user requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/requirements.txt

COPY --chown=user:user . /app

USER user

EXPOSE 7860

CMD ["python", "app.py", "serve", "--host", "0.0.0.0", "--port", "7860"]
