FROM python:3.12-slim

WORKDIR /app

# System deps kept minimal on purpose -- no torch/build-essential needed
# with the default "hashing" embedding backend.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Local Qdrant data + demo fixtures ship inside the image, so the knowledge
# base is populated on first boot with no external calls required.
ENV PYTHONUNBUFFERED=1
ENV QDRANT_PATH=/app/data/qdrant_local

# Hugging Face Spaces injects $PORT; default to 7860 for local `docker run`.
EXPOSE 7860

CMD ["sh", "-c", "streamlit run ui/streamlit_app.py --server.port=${PORT:-7860} --server.address=0.0.0.0 --server.headless=true --server.enableCORS=false --server.enableXsrfProtection=false"]

# To run the FastAPI service instead (e.g. for the production-style
# endpoint described in the README), override the command:
#   docker run -p 8000:8000 -e PORT=8000 <image> \
#     uvicorn src.main:app --host 0.0.0.0 --port 8000
