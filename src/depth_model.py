import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image

# Import von Depth Anything 3
try:
    from depth_anything_3.api import DepthAnything3
except ImportError:
    raise ImportError("Das Modul 'depth_anything_3' wurde nicht gefunden. Bitte installieren Sie es (siehe README von Depth Anything 3).")

class DepthEstimator:
    """
    Depth estimation using Depth Anything 3 (DA3)
    """
    def __init__(self, model_size='small', device=None):
        """
        Initialize the depth estimator using DA3 architectures.
        
        Args:
            model_size (str): Model size ('small', 'base', 'large')
            device (str): Device to run inference on ('cuda', 'cpu', 'mps')
        """
        # Determine device
        if device is None:
            if torch.cuda.is_available():
                device = 'cuda'
            elif hasattr(torch, 'backends') and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device = 'mps'
            else:
                device = 'cpu'
        
        self.device = device
        
        # Set MPS fallback for operations not supported on Apple Silicon
        if self.device == 'mps':
            print("Using MPS device with CPU fallback for unsupported operations")
            os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
            self.pipe_device = 'cpu' # DA3 könnte auf MPS Probleme machen, Fallback-Logik beibehalten
            print("Forcing CPU/MPS setup depending on library support")
        else:
            self.pipe_device = self.device
        
        print(f"Using device: {self.device} for depth estimation")
        
        # Map model size to Depth Anything 3 model names 
        # DA3 bietet Main Series (Small, Base, Large) und spezialisierte Modelle
        model_map = {
            'small': 'depth-anything/DA3-SMALL',
            'base': 'depth-anything/DA3-BASE',
            'large': 'depth-anything/DA3-LARGE', 
            # Alternativ für 'large' könnte auch 'depth-anything/DA3MONO-LARGE' 
            # für reine Monokulare Aufgaben genutzt werden, aber DA3-LARGE ist universeller.
        }
        
        self.model_name = model_map.get(model_size.lower(), model_map['small'])
        
        # Load Model
        try:
            # DA3 verwendet die from_pretrained Methode via Hugging Face Hub Integration [cite: 13]
            print(f"Loading Depth Anything 3 model: {self.model_name}...")
            self.model = DepthAnything3.from_pretrained(self.model_name)
            
            # Move to device
            if self.device == 'cuda':
                self.model = self.model.cuda()
            elif self.device == 'mps':
                self.model = self.model.to('mps')
            else:
                self.model = self.model.cpu()
                
            self.model.eval()
            print(f"Loaded {self.model_name} on {self.device}")
            
        except Exception as e:
            print(f"Error loading model on {self.device}: {e}")
            print("Falling back to CPU")
            self.device = 'cpu'
            self.model = DepthAnything3.from_pretrained(self.model_name).cpu()
            self.model.eval()
            print(f"Loaded {self.model_name} on CPU (fallback)")
    
    def estimate_depth(self, image):
        """
        Estimate depth from an image using DA3 inference API.
        
        Args:
            image (numpy.ndarray): Input image (BGR format from OpenCV)
            
        Returns:
            numpy.ndarray: Depth map (normalized to 0-1 for visualization consistency)
        """
        # Convert BGR to RGB (DA3 expects RGB images)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # DA3 API inference [cite: 13]
        # Die inference Methode akzeptiert Listen von np.arrays oder Pfaden.
        # Wir nutzen die Standard-Parameter für beste Monokulare Ergebnisse.
        try:
            with torch.no_grad():
                # inference liefert ein Prediction Objekt zurück 
                prediction = self.model.inference(
                    [image_rgb], 
                    process_res_method="upper_bound_resize", # Standard resizing Methode von DA3
                    ref_view_strategy="saddle_balanced"      # Strategie für Referenzansicht (relevant bei Multi-View, hier Standard)
                )
                
            # Extrahiere Depth Map
            # prediction.depth ist ein numpy array [N, H, W] [cite: 22]
            depth_map = prediction.depth[0] 
            
        except RuntimeError as e:
            if self.device == 'mps':
                print(f"MPS error during inference: {e}. Retrying on CPU.")
                self.model = self.model.cpu()
                with torch.no_grad():
                    prediction = self.model.inference([image_rgb])
                    depth_map = prediction.depth[0]
                self.device = 'cpu' # Stay on CPU if MPS failed
            else:
                raise e
        
        # Normalize depth map to 0-1 (wie im Originalskript für Konsistenz)
        # DA3 kann metrische Tiefe liefern, aber für Visualisierung normalisieren wir hier.
        depth_min = depth_map.min()
        depth_max = depth_map.max()
        
        if depth_max > depth_min:
            depth_map = (depth_map - depth_min) / (depth_max - depth_min)
        
        return depth_map
    
    def colorize_depth(self, depth_map, cmap=cv2.COLORMAP_INFERNO):
        """
        Colorize depth map for visualization
        
        Args:
            depth_map (numpy.ndarray): Depth map (normalized to 0-1)
            cmap (int): OpenCV colormap
            
        Returns:
            numpy.ndarray: Colorized depth map (BGR format)
        """
        depth_map_uint8 = (depth_map * 255).astype(np.uint8)
        colored_depth = cv2.applyColorMap(depth_map_uint8, cmap)
        return colored_depth
    
    def get_depth_at_point(self, depth_map, x, y):
        """
        Get depth value at a specific point
        
        Args:
            depth_map (numpy.ndarray): Depth map
            x (int): X coordinate
            y (int): Y coordinate
            
        Returns:
            float: Depth value at (x, y)
        """
        if 0 <= y < depth_map.shape[0] and 0 <= x < depth_map.shape[1]:
            return depth_map[y, x]
        return 0.0
    
    def get_depth_in_region(self, depth_map, bbox, method='median'):
        """
        Get depth value in a region defined by a bounding box
        
        Args:
            depth_map (numpy.ndarray): Depth map
            bbox (list): Bounding box [x1, y1, x2, y2]
            method (str): Method to compute depth ('median', 'mean', 'min')
            
        Returns:
            float: Depth value in the region
        """
        x1, y1, x2, y2 = [int(coord) for coord in bbox]
        
        # Ensure coordinates are within image bounds
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(depth_map.shape[1] - 1, x2)
        y2 = min(depth_map.shape[0] - 1, y2)
        
        # Extract region
        region = depth_map[y1:y2, x1:x2]
        
        if region.size == 0:
            return 0.0
        
        # Compute depth based on method
        if method == 'median':
            return float(np.median(region))
        elif method == 'mean':
            return float(np.mean(region))
        elif method == 'min':
            return float(np.min(region))
        else:
            return float(np.median(region))