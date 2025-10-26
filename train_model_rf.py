import cv2
import os
import joblib
import time
import numpy as np
from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

# ------------------------------------------------------------
# Fonction pour extraire des caractéristiques combinées d'une image
# ------------------------------------------------------------
def extract_combined_features(image_path):
    """
    Charge une image en niveaux de gris, redimensionne, et extrait :
    - Histogramme des intensités
    - Features HOG (Histogram of Oriented Gradients)
    - Moyenne et écart type des pixels

    Args:
        image_path (str): Chemin de l'image

    Returns:
        np.ndarray: vecteur de caractéristiques combinées
    """
    # Lire l'image en niveaux de gris
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        print("Failed to load image")
        return None

    # Redimensionner pour standardiser toutes les images
    image_resized = cv2.resize(image, (128, 128))

    # Histogramme des intensités (32 bins)
    hist = cv2.calcHist([image_resized], [0], None, [32], [0, 256])
    hist = cv2.normalize(hist, hist).flatten()  # Normalisation et conversion en 1D

    # Extraction des features HOG
    hog_features = hog(image_resized, orientations=6, pixels_per_cell=(8, 8),
                       cells_per_block=(2, 2), block_norm="L2-Hys", visualize=False)

    # Moyenne et écart type des intensités de l'image
    mean_img = np.mean(image_resized)
    std_img = np.std(image_resized)

    # Combiner toutes les caractéristiques en un seul vecteur
    return np.hstack([hist, hog_features, mean_img, std_img])


# ------------------------------------------------------------
# Fonction pour entraîner un modèle Random Forest
# ------------------------------------------------------------
def entraine_rf():
    """
    Charge le dataset, extrait les features si nécessaire, puis entraîne un modèle Random Forest.
    Les features sont sauvegardées pour réutilisation future.
    """
    dataset_path = r"C:/Users/aya/Downloads/archive/plantvillage dataset/grayscale"
    features_file = "features_multiclass_dataset.npz"  # fichier pour stocker les features extraites
    model_file = "rf_model.joblib"  # fichier pour sauvegarder le modèle entraîné
    max_images_per_class = 200  # limiter le nombre d'images par classe pour accélérer le traitement

    start_time = time.time()

    # Vérifier si les features ont déjà été extraites
    if os.path.exists(features_file):
        data = np.load(features_file)
        X = data["X"]
        y = data["y"]

    else:
        print("🔄 Extraction des caractéristiques...")
        X, y = [], []

        # Parcourir chaque dossier de classe
        for class_folder in os.listdir(dataset_path):
            class_path = os.path.join(dataset_path, class_folder)

            if not os.path.isdir(class_path):
                continue

            label = class_folder
            img_files = os.listdir(class_path)[:max_images_per_class]

            # Parcourir chaque image
            for img_file in img_files:
                img_path = os.path.join(class_path, img_file)

                try:
                    # Extraire les caractéristiques combinées
                    features = extract_combined_features(img_path)
                    X.append(features)
                    y.append(label)

                except Exception as e:
                    print(e)

        # Convertir en arrays NumPy et sauvegarder
        X = np.array(X)
        y = np.array(y)
        np.savez_compressed(features_file, X=X, y=y)

    # Séparer le dataset en train/test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Entraîner le modèle Random Forest
    print("🌲 Entraînement du modèle Random Forest...")
    rf = RandomForestClassifier(n_estimators=100)
    rf.fit(X_train, y_train)

    # Sauvegarder le modèle entraîné
    joblib.dump(rf, model_file)
    print(f"✅ Modèle Random Forest sauvegardé sous : {model_file} dans {time.time()-start_time:.2f} secondes")

    return rf, X_test, y_test


# ------------------------------------------------------------
# Fonction pour évaluer le modèle
# ------------------------------------------------------------
def evalue_model(rf, X_test, y_test):
    """
    Évalue le modèle Random Forest sur le jeu de test et affiche :
    - Matrice de confusion
    - Rapport de classification
    - Exactitude, précision, rappel, F1-score
    """
    y_pred = rf.predict(X_test)

    # Matrice de confusion
    cm = confusion_matrix(y_test, y_pred)
    print("📊 Matrice de confusion :")
    print(cm)

    # Rapport de classification
    cr = classification_report(y_test, y_pred)
    print("📄 Rapport de classification :")
    print(cr)

    # Calcul des métriques globales
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted")
    recall = recall_score(y_test, y_pred, average="weighted")
    f1 = f1_score(y_test, y_pred, average="weighted")

    print(f"✅ Exactitude globale : {accuracy * 100:.2f}%")
    print(f"✅ Précision globale : {precision * 100:.2f}%")
    print(f"✅ Rappel globale : {recall * 100:.2f}%")
    print(f"✅ F1-Score globale : {f1 * 100:.2f}%")


# ------------------------------------------------------------
# Bloc principal
# ------------------------------------------------------------
if __name__ == "__main__":
    # Entraîner le modèle et récupérer le jeu de test
    rf, X_test, y_test = entraine_rf()

    # Évaluer le modèle
    evalue_model(rf, X_test, y_test)
