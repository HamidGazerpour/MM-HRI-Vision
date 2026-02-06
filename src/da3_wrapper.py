import torch
import cv2
import numpy as np
import sys
import traceback
from PIL import Image 

# Import Versuch
try:
    from depth_anything_3.api import DepthAnything3
except ImportError as e:
    print("FEHLER: Konnte 'depth_anything_3' nicht importieren.")
    raise e

class DA3Estimator:
    def __init__(self, model_type="depth-anything/da3-base", device=None):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
            
        print(f"[DA3] Initialisiere Modell '{model_type}' auf {self.device}...")
        
        try:
            self.model = DepthAnything3.from_pretrained(model_type).to(self.device).eval()
            print("[DA3] Modell erfolgreich geladen.")
        except Exception as e:
            print(f"[DA3] Fehler beim Laden: {e}")
            raise e

    def predict_depth(self, image):
        if image is None or image.size == 0:
            return None

        # 1. Konvertierung zu RGB
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image

        # 2. Umwandlung in PIL Image
        pil_image = Image.fromarray(image_rgb)

        # 3. Inference
        try:
            with torch.no_grad():
                # --- FIX: Wir übergeben eine LISTE [pil_image], nicht das Bild allein ---
                prediction = self.model.inference([pil_image])
            
            # 4. Ergebnis extrahieren
            # Prüfen ob Dictionary oder Objekt
            if isinstance(prediction, dict):
                depth = prediction['depth']
            elif hasattr(prediction, 'depth'):
                depth = prediction.depth
            else:
                print(f"[DA3] Unbekanntes Rückgabeformat.")
                return None

            # Tensor zu Numpy und Batch-Dimension entfernen
            if isinstance(depth, torch.Tensor):
                depth = depth.cpu().numpy()
            
            # Shape ist meistens (1, H, W) -> wir brauchen (H, W)
            if depth.ndim == 3:
                depth = depth.squeeze(0)
                
            return depth

        except Exception:
            print("\n[DA3] FEHLER WÄHREND DER INFERENCE:")
            traceback.print_exc()
            return None

# ==========================================
# TEST BEREICH
# ==========================================
if __name__ == "__main__":
    print("--- Starte DA3 Wrapper Test (Liste-Fix) ---")
    
    h, w = 480, 640
    test_img = np.zeros((h, w, 3), dtype=np.uint8) + 100
    cv2.circle(test_img, (w//2, h//2), 100, (255, 255, 255), -1)
    
    try:
        estimator = DA3Estimator() 
        
        print(f"Starte Inference für Bild ({w}x{h})...")
        depth_map = estimator.predict_depth(test_img)
        
        if depth_map is not None:
            print(f"✅ Erfolg! Tiefenkarte Shape: {depth_map.shape}")
            
            depth_vis = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX)
            depth_vis = cv2.applyColorMap(depth_vis.astype(np.uint8), cv2.COLORMAP_MAGMA)
            
            cv2.imshow("Test Original", test_img)
            cv2.imshow("Test Depth", depth_vis)
            print("Drücke eine Taste zum Beenden.")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        else:
            print("❌ Inference lieferte 'None' zurück.")
            
    except Exception as e:
        print(f"\n❌ Fehler im Test-Loop:")
        traceback.print_exc()