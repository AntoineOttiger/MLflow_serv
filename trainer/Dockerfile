FROM python:3.11-slim

WORKDIR /app

# Copie et installation des dépendances
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copie du script d'entraînement
COPY train.py .

# Lance l'entraînement au démarrage du conteneur
CMD ["python", "train.py"]
