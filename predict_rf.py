from train_model_rf import *  # Importer les fonctions et classes du fichier d'entraînement RF
import numpy as np
import joblib  # Pour charger le modèle Random Forest sauvegardé

# ------------------------------------------------------------
# Fonction de prédiction sur une image déjà traitée
# ------------------------------------------------------------
def predict_processed_image_rf(processed_image_path):
    """
    Prédit la classe d'une image traitée en utilisant le modèle Random Forest entraîné.

    Args:
        processed_image_path (str): Chemin de l'image traitée (grayscale, filtrée, redimensionnée)

    Returns:
        dict: Dictionnaire contenant :
            - 'classe': Classe prédite complète
            - 'plante': Type de plante
            - 'maladie': Nom de la maladie (ou 'inconnu')
            - 'confiance': Pourcentage de confiance du modèle
    """
    try:
        # Charger le modèle Random Forest sauvegardé
        model = joblib.load('rf_model.joblib')

        # Extraire les caractéristiques combinées de l'image
        # reshape(1, -1) pour créer un tableau 2D compatible avec scikit-learn
        features = extract_combined_features(processed_image_path).reshape(1, -1)

        # Prédiction de la classe
        prediction = model.predict(features)[0]

        # Probabilités associées à chaque classe
        probabilities = model.predict_proba(features)[0]

        # Confiance = probabilité maximale parmi toutes les classes
        confiance = round(np.max(probabilities) * 100, 2)

        # Séparer la classe en plante_type et maladie si le format "plante___maladie" est utilisé
        if "___" in prediction:
            plante_type, maladie = prediction.split("___")
        else:
            plante_type = prediction
            maladie = "inconnu"

        # Retourner un dictionnaire avec toutes les informations utiles
        return {
            'classe': prediction,
            'plante': plante_type,
            'maladie': maladie,
            'confiance': confiance
        }

    except Exception as e:
        # En cas d'erreur (fichier manquant, modèle non trouvé, etc.), afficher l'erreur
        print(e)
        return None
