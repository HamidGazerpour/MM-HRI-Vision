# depth_alignment.py
import numpy as np
import cv2

class DepthAligner:
    def __init__(self):
        self.scale_history = []
        self.max_history = 5 # Glättung über 5 Frames

    def align(self, da3_relative, realsense_mm):
        """ Skaliert DA3 (relativ) auf RealSense (metrisch) """
        # RealSense mm zu Meter
        rs_meters = realsense_mm.astype(np.float32) * 0.001
        
        # Resize DA3 falls nötig
        h, w = rs_meters.shape
        if da3_relative.shape != (h, w):
            da3_relative = cv2.resize(da3_relative, (w, h))

        # Maske: Nutze nur valide Tiefenwerte (0.2m bis 3m)
        valid_mask = (rs_meters > 0.2) & (rs_meters < 3.0) & (da3_relative > 0)
        
        # Fallback, wenn keine guten Daten da sind
        if np.sum(valid_mask) < 50:
            return da3_relative * 0.001 # Dummy Skalierung

        # Median berechnen (robust gegen Rauschen)
        da3_med = np.median(da3_relative[valid_mask])
        rs_med = np.median(rs_meters[valid_mask])

        if da3_med == 0: da3_med = 0.001
        
        # Faktor berechnen
        scale = rs_med / da3_med
        
        # Glätten
        self.scale_history.append(scale)
        if len(self.scale_history) > self.max_history:
            self.scale_history.pop(0)
            
        smooth_scale = np.mean(self.scale_history)
        
        return da3_relative * smooth_scale