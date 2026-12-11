# same Python and library versions that trained the models (needed to load the .pkl files)
FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --default-timeout=300 --retries 10 -r requirements.txt
COPY app.py utils.py ./
COPY models/ models/
EXPOSE 5000
CMD ["python", "app.py"]
