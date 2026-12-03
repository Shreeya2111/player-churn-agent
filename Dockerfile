# image for the API only: no raw data, no notebooks and no key
FROM python:3.13-slim
WORKDIR /app

# lightgbm needs this system library
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

# requirements first, so this layer is reused when only the code changes
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/ src/
COPY models/ models/
COPY reports/results/ reports/results/
RUN mkdir -p data/processed logs

# do not run as root, but the app still has to write the logs
RUN useradd --create-home app && chown app logs
USER app

# data/processed/ is not copied (the data has no stated licence), mount it when you run the container.
# the key is passed at run time with -e GOOGLE_API_KEY, it is never part of the image.
EXPOSE 8000
CMD ["uvicorn", "api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
