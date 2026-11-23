# Build from the REPO ROOT so the backend can reuse src/ and models/:
#   docker build -f web-setup/Dockerfile -t dermassist-api .
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

# CPU-only PyTorch keeps the image and memory use small; only what the three modules import is installed
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
RUN pip install fastapi "uvicorn[standard]" python-multipart numpy Pillow

WORKDIR /app
COPY src/inference ./src/inference
COPY src/explainability ./src/explainability
COPY src/decision ./src/decision
COPY models/P2b_seed0_best.pt models/temperature_calibration.pt ./models/
COPY web-setup/backend/app.py ./web-setup/backend/app.py

# fail the build early if the weights are Git LFS pointer files instead of real files
RUN test "$(stat -c%s models/P2b_seed0_best.pt)" -gt 1000000 || (echo "Model file is a Git LFS pointer: run git lfs pull" && exit 1)

WORKDIR /app/web-setup/backend
# set CORS_ORIGINS to your frontend address (comma-separated) when deploying
ENV CORS_ORIGINS=http://localhost:5173
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8080}"]
