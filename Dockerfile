# GPU image for this repo.
#   docker build -t dsc180a-edm .
#   docker run --gpus all --rm -v "$PWD":/workspace dsc180a-edm python run.py all
# Mounting the repo (-v) keeps the figures, results and downloads on your machine.
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

WORKDIR /workspace
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
CMD ["python", "run.py", "all"]
