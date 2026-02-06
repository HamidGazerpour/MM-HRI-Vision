import pyrealsense2 as rs
import numpy as np
import cv2
import torch
import open3d as o3d
from PIL import Image
from depth_anything_3.api import DepthAnything3

# --- KONFIGURATION ---
MODEL_TYPE = "DA3-BASE" 
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def get_realsense_snapshot():
    print("Starte RealSense...")
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    
    pipeline.start(config)
    try:
        # Aufwärmen
        for _ in range(15):
            pipeline.wait_for_frames()
            
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            raise RuntimeError("Kein Bild!")

        color_image = np.asanyarray(color_frame.get_data())
        
        # Intrinsics direkt als Dictionary holen (einfacher für manuelle Rechnung)
        intr = color_frame.profile.as_video_stream_profile().get_intrinsics()
        intrinsics_dict = {
            'width': intr.width, 'height': intr.height,
            'fx': intr.fx, 'fy': intr.fy,
            'cx': intr.ppx, 'cy': intr.ppy
        }
        
        return color_image, intrinsics_dict
    finally:
        pipeline.stop()

def create_point_cloud_numpy(color_image, depth_map, intr):
    print("Erstelle 3D-Modell (Numpy Methode)...")
    
    # --- FIX: Dimensionen bereinigen ---
    # Falls das Array 3 Dimensionen hat (z.B. 720x1280x1), machen wir es flach zu 720x1280
    if depth_map.ndim == 3:
        depth_map = depth_map.squeeze()
    
    height, width = depth_map.shape
    
    # 1. Pixel-Koordinaten Grid erstellen
    x_grid, y_grid = np.meshgrid(np.arange(width), np.arange(height))
    
    # 2. Tiefe vorbereiten
    z = depth_map.flatten()
    x = x_grid.flatten()
    y = y_grid.flatten()
    
    # Maske für gültige Tiefenwerte
    valid_mask = z > 0
    z = z[valid_mask]
    x = x[valid_mask]
    y = y[valid_mask]
    
    # 3. 3D Projektion
    # Umrechnung Pixel -> 3D Meter
    # Da unsere 'künstliche Tiefe' in mm (float32) vorliegt, teilen wir durch 1000
    z_meters = z / 1000.0
    
    x_3d = (x - intr['cx']) * z_meters / intr['fx']
    y_3d = (y - intr['cy']) * z_meters / intr['fy']
    z_3d = z_meters
    
    # Zusammenfügen
    points = np.stack((x_3d, y_3d, z_3d), axis=-1)
    
    # 4. Farben
    color_rgb = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
    colors = color_rgb.reshape(-1, 3)
    # WICHTIG: Auch hier sicherstellen, dass die Maske passt
    # Falls resize verwendet wurde, kann es sein, dass flatten() eine andere Größe hat,
    # aber da wir oben sicherstellen, dass depth und color gleich groß sind, passt das.
    if colors.shape[0] != valid_mask.shape[0]:
         # Fallback falls color image anders ist (sollte nicht passieren)
         colors = cv2.resize(color_rgb, (width, height)).reshape(-1, 3)
         
    colors = colors[valid_mask] / 255.0
    
    # 5. Open3D Objekt
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    
    # Drehen
    pcd.transform([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
    
    return pcd

def main():
    # 1. Bild holen
    image_bgr, intrinsics = get_realsense_snapshot()
    image_pil = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    
    # 2. DA3
    print(f"Lade DA3 Modell ({MODEL_TYPE})...")
    model = DepthAnything3.from_pretrained(f"depth-anything/{MODEL_TYPE}").to(DEVICE)
    
    print("Berechne Tiefe mit KI...")
    results = model.inference([image_pil])
    
    if isinstance(results, list): output = results[0]
    else: output = results

    # Daten holen
    depth_map = output.depth
    if isinstance(depth_map, torch.Tensor):
        depth_map = depth_map.detach().cpu().numpy()

    depth_map = depth_map.squeeze()
        
    # Resize auf exakte Kamera-Auflösung
    h, w = image_bgr.shape[:2]
    if depth_map.shape[:2] != (h, w):
        depth_map = cv2.resize(depth_map, (w, h), interpolation=cv2.INTER_LINEAR)

    # Künstliche Normalisierung (da DA3-BASE relativ ist)
    # Mapping auf 0.5m bis 2.5m (in Millimetern: 500 bis 2500)
    d_min, d_max = depth_map.min(), depth_map.max()
    depth_normalized = (depth_map - d_min) / (d_max - d_min) # 0..1
    depth_mm = (depth_normalized * 2000.0 + 500.0).astype(np.float32) # 500..2500 mm
    
    print(f"Depth Stats (mm): Min={depth_mm.min():.1f}, Max={depth_mm.max():.1f}")

    # 3. Punktwolke erstellen (Numpy Methode)
    pcd = create_point_cloud_numpy(image_bgr, depth_mm, intrinsics)
    
    # 4. Anzeigen
    if pcd and len(pcd.points) > 0:
        print(f"Öffne 3D-Ansicht mit {len(pcd.points)} Punkten...")
        coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3)
        o3d.visualization.draw_geometries([pcd, coord], window_name="DA3 Manual Cloud")
    else:
        print("FEHLER: Immer noch keine Punkte.")

if __name__ == "__main__":
    main()