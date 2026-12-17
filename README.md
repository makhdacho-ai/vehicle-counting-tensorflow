# 🚗 Détection et comptage intelligent des véhicules

Projet de vision par ordinateur utilisant l'intelligence artificielle pour détecter, suivre et compter automatiquement les véhicules dans une vidéo de circulation.

## Fonctionnalités

- Détection des voitures, camions, bus, motos et vélos.
- Comptage des véhicules franchissant une ligne de détection.
- Estimation de la vitesse et de la direction.
- Reconnaissance de la couleur des véhicules.
- Sauvegarde des véhicules détectés.
- Exportation des informations au format CSV.
- Visualisation des résultats sur la vidéo.

## Technologies utilisées

- Python
- TensorFlow
- SSD MobileNet V1
- OpenCV
- NumPy
- KNN
- Docker

## Installation

### 1. Télécharger le projet

```bash
git clone https://github.com/makhdacho-ai/vehicle-counting-tensorflow.git
cd vehicle-counting-tensorflow
```

### 2. Créer un environnement virtuel

```bash
python3 -m venv .venv
```

### 3. Activer l'environnement

Sur macOS :

```bash
source .venv/bin/activate
```

Sur Windows :

```bash
.venv\Scripts\activate
```

### 4. Installer les dépendances

```bash
pip install -r requirements.txt
```

## Exécution

Une vidéo de démonstration est disponible dans le projet : `input_video.mp4`.

Pour lancer l'analyse et enregistrer les résultats :

```bash
python vehicle_detection_main.py imwrite
```

Pour afficher les résultats dans une fenêtre :

```bash
python vehicle_detection_main.py imshow
```

## Paramètres disponibles

| Paramètre | Description | Valeur par défaut |
|---|---|---|
| `--threshold` | Seuil de confiance | 0.25 |
| `--roi-ratio` | Position de la ligne de comptage | 0.57 |
| `--history-size` | Taille de l'historique | 5 |
| `--max-frames` | Nombre maximal d'images | Sans limite |
| `--detected-dir` | Dossier des véhicules détectés | `detected_vehicles` |

Pour afficher toutes les options :

```bash
python vehicle_detection_main.py --help
```

## Résultats

Le système fournit les informations suivantes :

- Type du véhicule.
- Couleur estimée.
- Direction de déplacement.
- Vitesse estimée en km/h.
- Nombre total de véhicules comptabilisés.

Les données peuvent être enregistrées dans un fichier CSV contenant les colonnes :

```text
Vehicle Type/Size
Vehicle Color
Vehicle Movement Direction
Vehicle Speed (km/h)
```

Les images des véhicules détectés peuvent être sauvegardées dans le dossier `detected_vehicles`.

## Structure du projet

```text
vehicle-counting-tensorflow/
│
├── data/
├── ssd_mobilenet_v1_coco_2018_01_28/
├── utils/
│   ├── color_recognition_module/
│   ├── image_utils/
│   ├── speed_and_direction_prediction_module/
│   └── visualization_utils.py
├── tests/
├── input_video.mp4
├── vehicle_detection_main.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

## Exécution avec Docker

```bash
docker compose up --build
```

## Tests

```bash
pytest
```

## Améliorations envisagées

- Intégration de YOLO pour améliorer la détection.
- Ajout d'un système de suivi avancé.
- Analyse du trafic en temps réel.
- Création d'un tableau de bord interactif.
- Amélioration de la précision de l'estimation de vitesse.
