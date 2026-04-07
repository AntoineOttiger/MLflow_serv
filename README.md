# MLflow Pipeline — Docker Compose

Pipeline ML complet : entraînement → tracking MLflow → stockage MinIO.
Tourne sur un PC fixe (serveur), accessible depuis n'importe quelle machine du réseau.

## Structure du projet

```
mlflow-pipeline/
├── docker-compose.yml         ← PC fixe : tous les services (MLflow, MinIO, trainer)
├── docker-compose.laptop.yml  ← Laptop : uniquement le trainer
├── mlflow-server/
│   └── Dockerfile
└── trainer/
    ├── Dockerfile
    ├── requirements.txt
    └── train.py               ← script partagé entre PC fixe et laptop
```

## Sur le PC fixe (serveur)

### Premier démarrage

```bash
docker compose up --build
```

### Mettre à jour après modification du code

```bash
docker compose up --build
```

Docker recompile uniquement les images modifiées et recrée les conteneurs.
Les données dans les volumes (MinIO, MLflow DB) sont conservées.

### Démarrer en arrière-plan

```bash
docker compose up --build -d
```

### Commandes utiles

```bash
docker compose ps            # état des services
docker compose logs -f       # logs en temps réel
docker compose logs trainer  # logs du trainer uniquement
docker compose down          # arrêter (données conservées)
docker compose down -v       # arrêter + supprimer toutes les données
```

### Accès

- MLflow UI  → http://localhost:5000  (ou http://192.168.1.50:5000 depuis le réseau)
- MinIO UI   → http://localhost:9001  (user: minioadmin / pass: minioadmin123)

---

## Sur le laptop (client)

### Prérequis

- Docker Desktop installé (rien d'autre)

### Configuration

Ouvre docker-compose.laptop.yml et vérifie que l'IP correspond à ton PC fixe :

```yaml
MLFLOW_TRACKING_URI: http://192.168.1.50:5000   ← adapter si besoin
MLFLOW_S3_ENDPOINT_URL: http://192.168.1.50:9000
```

### Lancer un run

```bash
docker compose -f docker-compose.laptop.yml up --build
```

### Relancer sans rebuild

```bash
docker compose -f docker-compose.laptop.yml up
```

Les résultats apparaissent sur http://192.168.1.50:5000

---

## Modifier le code d'entraînement

Tout le code ML est dans trainer/train.py.
C'est le même fichier utilisé par le PC fixe et le laptop.

Après modification :

- PC fixe  → docker compose up --build
- Laptop   → docker compose -f docker-compose.laptop.yml up --build

## Récuperer l'IP dans Config livebox

- se connecter à http://192.168.1.1/
- Réseau -> DHCP -> Baux DHCP static -> IP = 192.168.1.16
