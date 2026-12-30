# STEP 10: The recipe for the backend image.
#
# An image is a package with Python, our packages and our code.
# A container is a running copy of an image.

# STEP 1: Start with a small Linux that already has Python.
FROM python:3.13-slim

# STEP 2: Show print() messages immediately in "docker compose logs".
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# STEP 3: Install the packages BEFORE copying the code. Docker remembers
# every step. If only our code changes, it can skip this slow step.
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

# STEP 4: Copy our code. The scripts are needed to load the graph.
COPY backend backend
COPY scripts scripts

# STEP 5: Do not run as the administrator (root). If someone breaks in,
# they can do less damage.
RUN useradd --create-home appuser
USER appuser

# STEP 6: Start the API. 0.0.0.0 means: accept calls from other
# containers. With 127.0.0.1 only this container could call it.
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
