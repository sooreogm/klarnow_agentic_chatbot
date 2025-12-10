FROM python:3.12-slim

# ======= App directory =======
WORKDIR /app

# ======= Install Python dependencies =======
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ======= Copy application =======
COPY . .

# ======= Expose port =======
EXPOSE 8000

# ======= Command to run the app =======
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]