# Classification visuelle des fruits (projet de deep learning)

À partir d'une photo RGB montrant un seul fruit, le modèle prédit l'espèce (pomme, banane, orange) et l'état visuel (sain ou pourri), soit 6 classes. Quatre approches sont comparées sur les mêmes données et le même protocole.

## Résultats sur le test (2 698 images)

| Modèle | Exactitude | Macro-F1 | Pourri prédit sain | Paramètres entraînables |
|---|---|---|---|---|
| A · MLP (pixels) | 0,533 | 0,519 | 37,4 % | 6 300 230 |
| B · CNN (3 blocs conv) | 0,764 | 0,770 | 9,6 % | 94 022 |
| C1 · VGG16 gelé | 0,848 | 0,850 | 10,0 % | 3 078 |
| **C2 · VGG16 dégelé** (retenu) | **0,907** | **0,910** | **3,9 %** | 14 717 766 |

## Notebooks (à ouvrir dans Google Colab, dans cet ordre)

| Notebook | Rôle |
|---|---|
| `Copy_of_personne1_donnees_manifeste_(3).ipynb` | Personne 1 : données, doublons (MD5, pHash), familles, manifeste et split train/val/test |
| `personne2_pipeline_A_B.ipynb` | Personne 2 : module commun `commun.py`, modèles A (MLP) et B (CNN) |
| `personne3_transfert_C1_C2_v2.ipynb` | Personne 3 : transfert VGG16, C1 (gelé) et C2 (dégelé), GPU requis |
| `personne4_evaluation.ipynb` | Personne 4 : évaluation sur le test, matrices de confusion, « pourri prédit sain », analyse des erreurs, export du modèle final |
| `personne4_demo.ipynb` | Démo : charger une photo JPEG/PNG → espèce, état et score softmax |

`commun.py` : fonctions partagées (chargement depuis le manifeste, augmentations, prétraitements, entraînement avec sélection sur le macro-F1 de validation).

## Accès aux données et aux modèles

- **Images** : téléchargées automatiquement avec `kagglehub` (jeu `sriramr/fruits-fresh-and-rotten-for-classification`). Si Kaggle demande une authentification, ajouter `KAGGLE_USERNAME` et `KAGGLE_KEY` dans les Secrets Colab.
- **Sorties et modèles** : dossier Google Drive `MyDrive/projet_fruits/` (non versionné ici, les fichiers `.keras` dépassant la limite de GitHub) :
  - `outputs/` : manifeste et fichiers de la Personne 1
  - `modeles/` : A, B, C1, C2 et leurs fiches de configuration
  - `evaluation/` : prédictions, tableaux, figures
  - `export/` : `modele_final.keras` (C2) et `modele_final.json`
- Pour un autre compte : partager le dossier `projet_fruits`, puis *Ajouter un raccourci dans Drive* à la racine de « Mon Drive ».

## Reproduire

1. Personne 1 avec `SAUVER_SUR_DRIVE = True`
2. Personne 2 (CPU possible)
3. Personne 3 (GPU T4)
4. Personne 4 : évaluation, puis démo depuis une session vierge

## Rapport

`rapport_classification_fruits.pdf` : rapport comparatif (données, protocole, résultats, analyse des erreurs, choix final, limites).
