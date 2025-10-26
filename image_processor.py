from PIL import Image
from datetime import datetime
import numpy as np
import cv2
import os

# ------------------------------------------------------------
# Fonction pour appliquer un filtre de netteté (unsharp mask)
# ------------------------------------------------------------
def unsharp_image_fixed(image, sigma=1.0, strenghth=0, threshold=0):
    """
    Applique un filtre unsharp mask à une image pour renforcer les contours.

    Args:
        image (np.ndarray): Image en niveaux de gris (uint8 ou float).
        sigma (float): Écart type pour le flou gaussien.
        strenghth (float): Intensité du masque pour la netteté.
        threshold (float): Seuil minimal pour appliquer le masque.

    Returns:
        np.ndarray: Image sharpened (uint8).
    """
    # Convertir l'image en float32 pour éviter les débordements
    image_f = image.astype(np.float32)

    # Appliquer un flou gaussien
    floue = cv2.GaussianBlur(image_f, (0, 0), sigma)

    # Calculer le masque de netteté
    masque = image_f - floue

    # Si un seuil est défini, annuler les petites variations
    if threshold > 0:
        masque[np.abs(masque) < threshold] = 0

    # Appliquer le masque à l'image originale pour améliorer la netteté
    sharpened = image_f + strenghth * masque

    # S'assurer que les valeurs restent dans l'intervalle [0, 255] et reconvertir en uint8
    sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)
    return sharpened


# ------------------------------------------------------------
# Fonction pour traiter une image en niveaux de gris et appliquer un filtre de netteté
# ------------------------------------------------------------
def traiter_image_grayscale_avec_unsharp(image_path, processed_folder, width=256, height=256):
    """
    Charge une image, la convertit en niveaux de gris, applique un filtre de netteté,
    ajuste le contraste, redimensionne et sauvegarde l'image traitée.

    Args:
        image_path (str): Chemin de l'image originale.
        processed_folder (str): Dossier où sauvegarder l'image traitée.
        width (int): Largeur finale de l'image.
        height (int): Hauteur finale de l'image.

    Returns:
        (PIL.Image, str): Image traitée (objet PIL) et nom du fichier sauvegardé.
    """
    try:
        # Lire l'image avec OpenCV
        image = cv2.imread(image_path)

        # Conversion en niveaux de gris
        image_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Filtre médian pour réduire le bruit
        filtered = cv2.medianBlur(image_gray, 3)

        # Application du filtre unsharp mask pour renforcer les contours
        enhaced = unsharp_image_fixed(filtered, sigma=2.0, strenghth=1.2, threshold=5)

        # Convertir en float32 pour ajuster le contraste
        img_array = enhaced.astype(np.float32)

        # Ajustement du contraste (simple linear scaling)
        img_array = np.clip((img_array - 128) * 1.1 + 128, 0, 255)

        # Conversion en objet PIL pour pouvoir redimensionner et sauvegarder
        image_final = Image.fromarray(img_array.astype(np.uint8))

        # Créer le dossier de sortie s'il n'existe pas
        os.makedirs(processed_folder, exist_ok=True)

        # Redimensionnement de l'image avec interpolation LANCZOS pour la qualité
        resample = getattr(Image, 'Resampling', Image).LANCZOS
        image_processed = image_final.resize(size=(width, height), resample=resample)

        # Générer un nom de fichier unique basé sur l'horodatage
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S%f")
        processed_filename = f"processed_{timestamp}.png"

        # Sauvegarder l'image traitée dans le dossier spécifié
        image_processed.save(os.path.join(processed_folder, processed_filename))

        # Retourner l'image PIL et le nom du fichier
        return image_processed, processed_filename

    except Exception as e:
        # Afficher l'erreur en cas de problème
        print(e)
