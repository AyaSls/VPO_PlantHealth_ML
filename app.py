# ------------------------------------------------------------
# Import des bibliothèques nécessaires
# ------------------------------------------------------------
from flask import Flask, request, render_template  # Flask pour créer l'application web
from image_processor import *  # Fonctions pour traiter les images (grayscale + unsharp)
from predict_rf import *  # Fonction de prédiction utilisant le modèle Random Forest
import os  # Pour manipuler les chemins de fichiers
from datetime import datetime  # Pour horodater les fichiers enregistrés

# ------------------------------------------------------------
# Initialisation de l'application Flask
# ------------------------------------------------------------
app = Flask(__name__)

# Configuration des dossiers et du modèle
app.config.update({
    'Original_Folder' : 'static/originals',  # Dossier pour les images originales
    'Traited_Folder' : 'static/traited',    # Dossier pour les images traitées
    'Model_path' : 'rf_model.joblib',       # Chemin du modèle Random Forest
})

# ------------------------------------------------------------
# Route principale (page d'accueil)
# ------------------------------------------------------------
@app.route('/', methods=['GET'])
def home():
    """
    Affiche la page HTML principale (plante.html) avec le formulaire de téléchargement.
    """
    return render_template("plante.html")


# ------------------------------------------------------------
# Route pour la prédiction
# ------------------------------------------------------------
@app.route('/predict', methods=['POST'])
def predict():
    """
    Reçoit une image depuis le formulaire, la sauvegarde, la traite,
    effectue la prédiction avec le modèle Random Forest, et renvoie
    les résultats à la page HTML.
    """
    results = {}  # Dictionnaire pour stocker les résultats ou les erreurs

    # Vérifier si un fichier a été envoyé
    if 'image' not in request.files:
       results['error'] = 'Aucun fichier envoyé'
       return render_template("plante.html", **results)

    # Récupérer l'image envoyée
    image_original = request.files['image']

    # Vérifier si le fichier est autorisé (jpg, jpeg, png)
    if fichier_allowed(image_original.filename):
        try:
            # --------------------------------------------------------
            # 1️⃣ Sauvegarder l'image originale
            # --------------------------------------------------------
            image_original_name = f"original_{datetime.now().strftime('%Y%m%d%H%M%S')}.jpg"
            image_original_path = os.path.join(app.config['Original_Folder'], image_original_name)
            image_original.save(image_original_path)
            results['original'] = image_original_path

            # --------------------------------------------------------
            # 2️⃣ Traiter l'image (grayscale + unsharp)
            # --------------------------------------------------------
            image_traited, image_traited_name = traiter_image_grayscale_avec_unsharp(
                image_original_path, app.config['Traited_Folder']
            )
            image_traited_path = os.path.join(app.config['Traited_Folder'], image_traited_name)
            results['traited'] = image_traited_path

            # --------------------------------------------------------
            # 3️⃣ Prédiction avec Random Forest
            # --------------------------------------------------------
            rf_results = predict_processed_image_rf(image_traited_path)

            if rf_results:
                results['classe'] = rf_results['classe']
                results['plante'] = rf_results['plante']
                results['maladie'] = rf_results['maladie']
                results['confiance'] = rf_results['confiance']
            else:
                results['error'] = "Échec de la prédiction."

        except Exception as e:
            results['error'] = f"Erreur lors du traitement : {str(e)}"

    else:
        results['error'] = "Fichier non autorisé"

    # Retourner la page HTML avec les résultats ou l'erreur
    return render_template("plante.html", **results)


# ------------------------------------------------------------
# Fonction utilitaire pour vérifier si le fichier est autorisé
# ------------------------------------------------------------
def fichier_allowed(filename):
    """
    Vérifie que le fichier a une extension autorisée (jpg, jpeg, png).

    Args:
        filename (str): Nom du fichier

    Returns:
        bool: True si le fichier est autorisé, False sinon
    """
    return "." in filename and filename.rsplit(".", 1)[1].lower() in {"jpg", "jpeg", "png"}


# ------------------------------------------------------------
# Lancer l'application Flask
# ------------------------------------------------------------
if __name__ == '__main__':
    # Démarrage du serveur Flask en local
    app.run()
