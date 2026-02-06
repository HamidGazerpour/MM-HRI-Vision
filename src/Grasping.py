# ==============================================================================
# --- GG-CNN MODEL DEFINITION (Leichtgewichtig) ---
# ==============================================================================
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

class GGCNN(nn.Module):
    def __init__(self, input_channels=1):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=9, stride=1, padding=3)
        self.conv2 = nn.Conv2d(32, 16, kernel_size=5, stride=1, padding=2)
        self.conv3 = nn.Conv2d(16, 8, kernel_size=3, stride=1, padding=1)
        self.pos_output = nn.Conv2d(8, 1, kernel_size=1, stride=1)
        self.cos_output = nn.Conv2d(8, 1, kernel_size=1, stride=1)
        self.sin_output = nn.Conv2d(8, 1, kernel_size=1, stride=1)
        self.width_output = nn.Conv2d(8, 1, kernel_size=1, stride=1)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        pos = self.pos_output(x)
        cos = self.cos_output(x)
        sin = self.sin_output(x)
        width = self.width_output(x)
        return pos, cos, sin, width

# Funktion zum Ausführen des Modells auf einem Depth-Crop
def predict_grasp_ggcnn(model, depth_crop, device):
    """
    Nimmt einen Crop (numpy), bereitet ihn vor und gibt (x, y, ang, width) zurück.
    Koordinaten sind relativ zum Crop!
    """
    # 1. Preprocessing (Größe 300x300 ist Standard für GGCNN)
    h, w = depth_crop.shape
    if h == 0 or w == 0: return None
    
    # Inpainting für fehlende Tiefenwerte (0)
    mask = (depth_crop == 0)
    if mask.all(): return None
    # Simples Inpainting: Mittelwert
    depth_crop[mask] = np.nanmedian(depth_crop) 
    
    # Normalisierung & Resize
    # GGCNN erwartet Bild mittig im Frame, wir skalieren es auf 300x300
    inp = cv2.resize(depth_crop, (300, 300))
    inp = (inp - inp.min()) / (inp.max() - inp.min() + 1e-6) # 0..1
    inp = (inp - 0.5) # -0.5 .. 0.5 (ungefähr)
    
    inp_tensor = torch.from_numpy(inp).float().unsqueeze(0).unsqueeze(0).to(device)

    # 2. Inference
    with torch.no_grad():
        pos, cos, sin, width = model(inp_tensor)

    # 3. Post-Processing (Bester Punkt finden)
    pos_map = pos.cpu().squeeze().numpy()
    cos_map = cos.cpu().squeeze().numpy()
    sin_map = sin.cpu().squeeze().numpy()
    width_map = width.cpu().squeeze().numpy()

    # Glätten hilft gegen Rauschen
    pos_map = gaussian_filter(pos_map, sigma=2.0)

    # Max Location finden (Pixel Koordinaten in 300x300)
    flat_idx = np.argmax(pos_map)
    py, px = np.unravel_index(flat_idx, pos_map.shape)
    
    # Werte auslesen
    ang = np.arctan2(sin_map[py, px], cos_map[py, px]) / 2.0
    width_val = width_map[py, px] * 150.0 # Skalierungsfaktor (muss ggf. kalibriert werden)

    # Zurückrechnen auf Originalgröße des Crops
    scale_x = w / 300.0
    scale_y = h / 300.0
    
    real_x = int(px * scale_x)
    real_y = int(py * scale_y)
    
    return real_x, real_y, ang, width_val