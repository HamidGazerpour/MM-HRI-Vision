import torch
import cv2
import numpy as np
from depth_anything_3.api import DepthAnything3

class DepthEstimatorDA3:
    def __init__(self, model_id="depth-anything/da3-base", device=None):
        """
        Initialisiert das Depth Anything 3 Model.
        """
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
            
        print(f"Lade Depth Anything 3 ({model_id}) auf {self.device}...")
        self.model = DepthAnything3.from_pretrained(model_id)
        self.model = self.model.to(device=self.device)
        print("DA3 Modell geladen.")

    def estimate(self, image):
        """
        Führt die Tiefenschätzung auf einem BGR-Bild (OpenCV Format) durch.
        
        Args:
            image (numpy.ndarray): Eingabebild im BGR Format (von cv2.imread oder Webcam).
            
        Returns:
            numpy.ndarray: Tiefenkarte (float32), gleiche Größe wie Input. 
                           Bei da3-base sind Werte relativ (disparity-like).
        """
        # DA3 erwartet RGB oder Pfade. Wir konvertieren BGR zu RGB.
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Inferenz durchführen (inference erwartet eine Liste von Bildern oder Pfaden)
        # Rückgabe ist ein Prediction-Objekt
        with torch.no_grad():
            prediction = self.model.inference([image_rgb])
        
        # Extrahiere die Tiefe des ersten (und einzigen) Bildes
        # Shape ist [N, H, W], wir brauchen [H, W]
        depth_map = prediction.depth[0]
        
        return depth_map

def get_object_depth_stats(depth_map, bbox, realsense_scale=None):
    """
    Berechnet Tiefe und geschätzte 'Dicke' basierend auf der Tiefenkarte und Bounding Box.
    
    Args:
        depth_map (numpy.ndarray): Die Tiefenkarte von DA3.
        bbox (list/array): [x1, y1, x2, y2] Koordinaten.
        realsense_scale (float, optional): Faktor um relative DA3-Werte in echte Meter umzurechnen.
                                           Falls None, werden relative Werte zurückgegeben.
    
    Returns:
        dict: {'distance': float, 'thickness_proxy': float}
    """
    x1, y1, x2, y2 = map(int, bbox)
    
    # Sicherstellen, dass Koordinaten im Bild liegen
    h, w = depth_map.shape
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    
    if x2 <= x1 or y2 <= y1:
        return {'distance': 0.0, 'thickness_proxy': 0.0}

    # Region of Interest (ROI) ausschneiden
    roi = depth_map[y1:y2, x1:x2]
    
    # Heuristik: 
    # Distanz = Median der Tiefe (robust gegen Ausreißer)
    # Dicke = (95. Perzentil - 5. Perzentil). 
    # Erklärung: Dies misst die Variation der Tiefe innerhalb des Objekts. 
    # Bei einem Blick von oben entspricht dies oft der Höhe des Objekts.
    distance = np.median(roi)
    thickness_proxy = np.percentile(roi, 95) - np.percentile(roi, 5)
    
    if realsense_scale:
        distance *= realsense_scale
        thickness_proxy *= realsense_scale

    return {
        'distance': distance,
        'thickness': thickness_proxy
    }