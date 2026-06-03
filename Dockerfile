# Step 1: Use an official lightweight Python runtime as a parent image
FROM python:3.10-slim

# Step 2: Set the working directory inside the container
WORKDIR /app

# Step 3: Install system dependencies required for image processing
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Step 4: Copy requirements first to leverage Docker caching capabilities
COPY requirements.txt .

# Step 5: Install the Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Step 6: Copy the rest of the application code into the container
COPY . .

# Step 7: Expose port 7860 (Hugging Face's default inbound port)
EXPOSE 7860

# Step 8: Run the application using Gunicorn for production-grade stability
CMD ["gunicorn", "-w", "2", "-b", "0.0.0.0:7860", "app:app"]