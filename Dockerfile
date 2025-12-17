FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TORCH_HOME=/opt/torch

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    ca-certificates \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY models/ ./models/

RUN python -c "import os; import torch; print('TORCH_HOME =', os.environ.get('TORCH_HOME')); print('Loading Silero VAD model...'); model, utils = torch.hub.load('snakers4/silero-vad', 'silero_vad', trust_repo=True, force_reload=False); print('Silero VAD cached successfully at', os.environ.get('TORCH_HOME'))"

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]