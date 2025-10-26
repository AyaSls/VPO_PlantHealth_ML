# 🌿 Projet de Vision par Ordinateur : Détection de Maladies des Plantes 🍃

## 👩‍💻 Réalisé par
- Aya Slassi  
- Oumayma Rokhssi  
- Kawtar Elbhiri  
- Bouthaina Tricha  
- Ghita Slaoui Hasnaoui  

Master Sciences de Données et Systèmes Intelligents (MST-SDSI)  
Faculté des Sciences et Techniques  

---

## 🎯 Objectif du Projet
Développer une application capable de **détecter automatiquement les maladies des feuilles de plantes** à partir d’images.  
Le projet combine des techniques de **traitement d’images** et de **Machine Learning (Random Forest)** pour classer les feuilles selon leur état de santé.

---

## ⚙️ Technologies Utilisées
- **Python 3**
- **OpenCV** → pour le traitement d’images (filtrage, contraste, détection de contours)  
- **Scikit-learn** → pour l’extraction de caractéristiques (HOG, histogrammes) et l’entraînement du modèle Random Forest  
- **Flask** → pour l’interface web d’interaction avec le modèle  
- **NumPy / Joblib / PIL** → pour la manipulation d’images et la sauvegarde des modèles  

---

## 🧠 Méthodologie
1. **Prétraitement des images**
   - Conversion en niveaux de gris  
   - Application d’un filtre *Unsharp Mask* pour améliorer la netteté  
   - Réduction du bruit avec un filtre médian  
   - Ajustement du contraste et redimensionnement à une taille fixe (128×128)

2. **Extraction des caractéristiques**
   - Histogramme d’intensité (32 bins)  
   - Descripteurs HOG (*Histogram of Oriented Gradients*)  
   - Moyenne et écart-type des pixels  

3. **Entraînement du modèle**
   - Modèle utilisé : **Random Forest Classifier**  
   - Jeu de données : **PlantVillage Dataset**  
   - Division : 80% pour l’entraînement et 20% pour le test  

4. **Évaluation**
   - Matrice de confusion  
   - Accuracy, précision, rappel et F1-score  

5. **Interface Web**
   - Upload d’une image de feuille  
   - Traitement automatique  
   - Affichage du résultat : plante, maladie prédite, et niveau de confiance (%)  

---

## 🌟 Résultats
- **Le modèle Random Forest atteint une meilleure précision globale par rapport aux autres modèles.**
- **Les images prétraitées permettent une meilleure distinction entre les feuilles saines et malades.**


---


## 📊 Dataset
- **Nom :** PlantVillage Dataset  
- **Source :** [Kaggle – PlantVillage Dataset](https://www.kaggle.com/datasets/emmarex/plantdisease)  
- Contient plusieurs classes d’images de feuilles saines et malades (plus de 50 000 images).


---


## 📂 Structure du Projet

📦 VPO_Vers2/
┣ 📜 app.py # Interface Flask
┣ 📜 image_processor.py # Traitement et filtrage d’images
┣ 📜 train_model_rf.py # Entraînement du modèle Random Forest
┣ 📜 predict_rf.py # Prédiction sur nouvelles images
┣ 📁 static/
┃ ┣ 📁 originals/ # Images uploadées
┃ ┗ 📁 traited/ # Images traitées
┣ 📁 templates/
┃ ┗ 📜 index.html # Page web principale
┣ 📜 requirements.txt # Dépendances du projet
┗ 📜 README.md # Documentation du projet



  
## 🚀 Exécution du Projet

### 1️⃣ Installer les dépendances
```bash
pip install -r requirements.txt

### 2️⃣ Entraîner le modèle
```bash
python train_model_rf.py

### 3️⃣ Lancer l’application Flask
```bash
python app.py



