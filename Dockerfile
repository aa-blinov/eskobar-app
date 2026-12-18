# Local server image (Naive Bayes fallback; no torch, small and fast).
# The public demo is the static GitHub Pages build in web/ — it needs no server.
FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY eskobar.py model.py server.py ./
COPY index.html ./
COPY manual_seed.json living_data.json train_data.json model.json ./
COPY assets ./assets

EXPOSE 8777
CMD ["python", "server.py", "8777"]
