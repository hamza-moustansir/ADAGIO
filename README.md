# Générer un fichier README.md
readme_content = """# 🧠 Adagio — Modèle EBM (Energy-Based Model) pour la génération d'images

Ce projet implémente un **Modèle Basé sur l'Énergie (EBM)** pour la génération d'images à partir du jeu de données MNIST, en utilisant TensorFlow/Keras. Le modèle est entraîné par un processus de **Contrastive Divergence** et utilise un mécanisme de **reprise d'entraînement** à partir de points de contrôle sauvegardés.

---

## 📁 Structure du projet
adagio.ipynb
├── Chargement et préparation des données (MNIST)
├── Définition de l'architecture EBM
├── Entraînement avec reprise depuis un checkpoint
├── Génération d'images après interruption
├── Visualisation des résultats
└── Évaluation des performances (boîtes à moustaches)


---

## 🔧 Fonctionnalités principales

### 1. **Reprise d'entraînement**
- Chargement des poids depuis `ebm_epoch_20.weights.h5`
- Reprise à l'époque 21 jusqu'à l'époque 40
- Gestion des avertissements liés aux optimiseurs

### 2. **Architecture du modèle**
- **Modèle de base** : Dense + ReLU + BatchNorm + Dropout
- **Sortie** : Score d'énergie (scalaire)
- **Fonction de perte** : Contrastive Divergence avec régularisation

### 3. **Génération d'images**
- Génération de 10 images après interruption
- Affichage en grille (format `28x28`)

### 4. **Évaluation**
- Comparaison des distributions d'énergie :
  - Données réelles (`e_real`)
  - Données tampon (`e_buffer`)
  - Bruit (`e_noise`)
- Visualisation par **boîtes à moustaches**

---

## ⚙️ Dépendances

```txt
tensorflow>=2.10
matplotlib
numpy
scikit-learn

🚀 Utilisation
1. Chargement des données
(x_train, _), (_, _) = tf.keras.datasets.mnist.load_data()

2. Construction du modèle
model = build_ebm(input_dim=28*28)

3. Entraînement
train_ebm(model, x_train, epochs=40, initial_epoch=20, checkpoint_path="...")

4. Génération
generated = generate_images(model, num_images=10)

5. Visualisation
plot_images(generated)
plot_energy_distributions(e_real, e_buffer, e_noise)

📊 Résultats
Le modèle génère des chiffres manuscrits plausibles.

Les distributions d'énergie permettent d'évaluer la qualité des échantillons générés.

Les courbes de perte montrent une convergence progressive.

⚠️ Notes importantes
L'entraînement a été interrompu manuellement à l'époque 21.

Un avertissement est affiché concernant les variables de l'optimiseur Adam.

Les checkpoints sont sauvegardés dans /content/drive/MyDrive/EBM_checkpoints/.

📈 Améliorations possibles
Ajouter un planificateur de taux d'apprentissage.

Expérimenter avec des architectures plus profondes.

Implémenter un échantillonnage de Langevin pour la génération.

Tester sur des données plus complexes (CIFAR-10, Fashion-MNIST).

📚 Références
Energy-Based Models (EBM) - Yann LeCun

Contrastive Divergence Learning - Hinton

TensorFlow - Custom training loops

👨‍💻 Auteur
Projet développé dans le cadre d'une exploration des modèles génératifs basés sur l'énergie.

📄 Licence
Ce projet est fourni à des fins éducatives et de recherche.
"""

Enregistrer le fichier README.md
with open('README.md', 'w', encoding='utf-8') as f:
f.write(readme_content)

print("✅ Fichier README.md créé avec succès!")

