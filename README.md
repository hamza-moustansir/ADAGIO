# ADAGIO - Energy-Based Model (EBM) pour la Génération d'Images MNIST

## Description

Ce projet implémente un **Energy-Based Model (EBM)** pour la génération d'images de chiffres MNIST. Le modèle utilise des réseaux de neurones convolutifs pour apprendre une fonction d'énergie qui distingue les images réelles des images générées, et utilise la dynamique de Langevin pour générer de nouvelles images.

## Architecture du Modèle

Le modèle EBM est construit avec une architecture CNN composée de :
- **4 couches convolutives** avec activation Swish
- **1 couche de mise à plat (Flatten)**
- **1 couche dense intermédiaire** (64 neurones)
- **1 couche de sortie** (1 neurone pour l'énergie)

### Architecture détaillée :
```
Input (32x32x1) 
  → Conv2D(16, 5x5, stride=2) 
  → Conv2D(32, 3x3, stride=2) 
  → Conv2D(64, 3x3, stride=2) 
  → Conv2D(64, 3x3, stride=2) 
  → Flatten 
  → Dense(64) 
  → Dense(1) [Énergie]
```

## Paramètres Principaux

| Paramètre | Valeur | Description |
|-----------|--------|-------------|
| `IMAGE_SIZE` | 32 | Taille des images (32x32 pixels) |
| `CHANNELS` | 1 | Nombre de canaux (niveaux de gris) |
| `STEP_SIZE` | 10 | Taille du pas pour la dynamique de Langevin |
| `STEPS` | 50 | Nombre de pas de Langevin pendant l'entraînement |
| `NOISE` | 0.005 | Niveau de bruit pour le sampling |
| `ALPHA` | 0.1 | Coefficient de régularisation |
| `GRADIENT_CLIP` | 0.03 | Seuil de clipping des gradients |
| `BATCH_SIZE` | 64 | Taille des lots d'entraînement |
| `BUFFER_SIZE` | 8192 | Taille du buffer de samples négatifs |
| `LEARNING_RATE` | 0.0001 | Taux d'apprentissage |
| `EPOCHS` | 20 | Nombre d'époques par session |

## Structure du Code

### 1. Setup & Imports
- Montage de Google Drive (pour Colab)
- Import des bibliothèques nécessaires (TensorFlow, NumPy, Matplotlib, Seaborn, etc.)

### 2. Paramètres
- Définition de tous les hyperparamètres du modèle
- Configuration des chemins pour les checkpoints et images

### 3. Fonctions Utilitaires

#### `preprocess(imgs)`
- Normalise les images dans la plage [-1, 1]
- Ajoute un padding de 2 pixels de chaque côté
- Ajoute une dimension de canal

#### `display_and_save(imgs, path, title)`
- Affiche et sauvegarde des images générées
- Supporte l'affichage dans le notebook ou la sauvegarde sur disque

### 4. Chargement des Données
- Charge le dataset MNIST
- Prépare les données d'entraînement et de test
- Crée des datasets TensorFlow avec batching et shuffle

### 5. Architecture du Réseau
- Construction du modèle de base (CNN) pour calculer l'énergie

### 6. Logique de Sampling

#### `generate_samples(model, inp_imgs, steps, step_size, noise)`
Implémente la dynamique de Langevin pour générer des échantillons :
1. Ajoute du bruit gaussien
2. Clippe les valeurs dans [-1, 1]
3. Calcule le gradient de l'énergie
4. Met à jour les images selon le gradient
5. Répète pour `steps` itérations

### 7. Buffer (Classe)

La classe `Buffer` maintient un réservoir d'échantillons négatifs :
- **Initialisation** : Crée des images aléatoires
- **`sample_new_exmps()`** : 
  - Mélange 5% d'images aléatoires avec 95% d'images du buffer
  - Applique la dynamique de Langevin
  - Met à jour le buffer avec les nouveaux échantillons

### 8. Modèle EBM (Classe)

La classe `EBM` hérite de `tf.keras.Model` et implémente :

#### Méthodes principales :
- **`call()`** : Passe avant (forward pass) du modèle
- **`train_step()`** : 
  - Ajoute du bruit aux images réelles
  - Génère des images négatives via le buffer
  - Calcule la loss : `cdiv + reg`
    - `cdiv` : Divergence contrastive = `mean(fake_energy) - mean(real_energy)`
    - `reg` : Régularisation = `alpha * mean(real_energy² + fake_energy²)`
  - Met à jour les poids via backpropagation

### 9. Instanciation et Chargement
- Crée l'instance du modèle EBM
- Compile avec l'optimiseur Adam
- **Reprise intelligente** : 
  - Détecte automatiquement le dernier checkpoint
  - Extrait le numéro d'époque depuis le nom du fichier
  - Reprend l'entraînement à partir de l'époque sauvegardée

### 10. Callbacks

#### `ImageSaverCallback`
- Sauvegarde des images générées à la fin de chaque époque
- Génère 10 images avec 100 pas de Langevin

#### `ModelCheckpoint`
- Sauvegarde les poids du modèle après chaque époque
- Format : `ebm_epoch_{epoch:02d}.weights.h5`

### 11. Entraînement
- Entraîne le modèle sur le dataset MNIST
- Supporte l'interruption manuelle (Ctrl+C)
- Sauvegarde automatique des checkpoints et images

### 12. Génération Finale
- Génère 10 images finales avec 1000 pas de Langevin (qualité maximale)
- Affiche les résultats dans le notebook

### 13. Évaluation Étendue

La fonction `run_extended_evaluation()` produit 4 visualisations :

1. **Histogramme de Séparation des Énergies** : Compare les distributions d'énergie des images réelles vs bruit aléatoire
2. **Courbe de Convergence** : Montre l'évolution de l'énergie pendant la génération (Langevin)
3. **Boîte à Moustaches** : Compare les énergies des images réelles, du buffer et du bruit
4. **Visualisation T-SNE** : Analyse la proximité structurelle entre images réelles et générées

## Utilisation

### Prérequis
- Google Colab (ou environnement Python avec TensorFlow)
- Accès à Google Drive (pour sauvegarder les checkpoints)

### Exécution
1. Ouvrir le notebook `adagio.ipynb` dans Google Colab
2. Exécuter toutes les cellules dans l'ordre
3. Le modèle commencera l'entraînement automatiquement
4. Les images générées seront sauvegardées dans `/content/drive/MyDrive/EBM_images/`
5. Les checkpoints seront sauvegardés dans `/content/drive/MyDrive/EBM_checkpoints/`

### Reprise d'Entraînement
Le code détecte automatiquement les checkpoints existants et reprend l'entraînement à partir de la dernière époque sauvegardée. Pour repartir de zéro, supprimez les fichiers dans `CHECKPOINT_DIR`.

## Fonctionnement de l'EBM

### Principe
Un Energy-Based Model apprend une fonction d'énergie `E(x)` telle que :
- Les images réelles ont une **faible énergie**
- Les images générées/bruit ont une **haute énergie**

### Entraînement
1. **Images positives** : Images réelles du dataset (énergie faible)
2. **Images négatives** : Images générées via Langevin depuis le buffer (énergie haute)
3. **Loss** : Maximise la différence entre énergies négatives et positives

### Génération
La génération utilise la **dynamique de Langevin** :
```
x_{t+1} = x_t - step_size * ∇E(x_t) + noise
```
Cette dynamique "descend" le gradient de l'énergie pour trouver des images avec faible énergie (donc réalistes).

## Fichiers Générés

- **Checkpoints** : `ebm_epoch_{XX}.weights.h5` - Poids du modèle
- **Images** : `epoch_{XX}.png` - Images générées par époque
- **Visualisations** : Graphiques d'évaluation (énergies, T-SNE, etc.)

## Notes Techniques

- Le modèle utilise `run_eagerly=True` pour un meilleur débogage
- Les gradients sont clippés à `±GRADIENT_CLIP` pour la stabilité
- Le buffer maintient un mélange de 5% d'images nouvelles et 95% d'anciennes
- Les images sont normalisées dans [-1, 1] et padding à 32x32

## Auteur

Projet ADAGIO - Modèle EBM pour génération d'images MNIST

