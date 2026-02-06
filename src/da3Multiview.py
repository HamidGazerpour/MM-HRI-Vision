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

def ensure_2d_depth(depth_data, target_h, target_w):
    """ Zwingt Daten in 2D (H, W) und behebt Shape-Fehler """
    if isinstance(depth_data, torch.Tensor):
        depth_data = depth_data.detach().cpu().numpy()
        
    depth_data = np.squeeze(depth_data)
    
    # Falls 3D (Channels first/last detection)
    if depth_data.ndim == 3:
        if depth_data.shape[0] < depth_data.shape[1]: depth_data = depth_data[0, :, :]
        else: depth_data = depth_data[:, :, 0]
        
    if depth_data.shape[:2] != (target_h, target_w):
        depth_data = cv2.resize(depth_data, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        
    return depth_data

def capture_sequence():
    """ 
    Nimmt eine Serie von Bildern auf (RGB + Aligned Depth).
    SPACE = Foto, Q = Fertig
    """
    print("Starte RealSense...")
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    
    align = rs.align(rs.stream.color)
    pipeline.start(config)
    
    shots = [] # Liste aus Dictionaries
    intrinsics_dict = None
    
    try:
        # Warmlaufen
        for _ in range(10): pipeline.wait_for_frames()

        while True:
            frames = pipeline.wait_for_frames()
            aligned_frames = align.process(frames)
            
            color_frame = aligned_frames.get_color_frame()
            depth_frame = aligned_frames.get_depth_frame()
            
            if not color_frame or not depth_frame: continue
            
            # Intrinsics einmalig speichern
            if intrinsics_dict is None:
                intr = color_frame.profile.as_video_stream_profile().get_intrinsics()
                intrinsics_dict = {
                    'width': intr.width, 'height': intr.height,
                    'fx': intr.fx, 'fy': intr.fy,
                    'cx': intr.ppx, 'cy': intr.ppy
                }
            
            # Bilder holen
            img_bgr = np.asanyarray(color_frame.get_data())
            depth_mm = np.asanyarray(depth_frame.get_data())
            
            # GUI
            disp = img_bgr.copy()
            cv2.putText(disp, f"Fotos: {len(shots)} (SPACE=Snap, Q=Calc)", (20, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("Multi-View Capture", disp)
            
            k = cv2.waitKey(1)
            if k == ord('q'): break
            elif k == 32: # Space
                print(f"Foto {len(shots)+1} aufgenommen.")
                shots.append({
                    'rgb': img_bgr,
                    'rs_depth': depth_mm
                })
                
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        
    return shots, intrinsics_dict

def calculate_global_scale(ai_depth_rel, rs_depth_mm):
    """
    Berechnet einen EINZIGEN Skalierungsfaktor für die ganze Szene
    basierend auf dem ersten Bild.
    """
    ai_flat = ai_depth_rel.flatten()
    rs_flat = rs_depth_mm.flatten().astype(np.float32)
    
    # Nur vertrauenswürdige RS-Daten (20cm - 2m)
    mask = (rs_flat > 200) & (rs_flat < 2000)
    
    if np.sum(mask) < 1000:
        print("[WARNUNG] Zu wenig Referenzpunkte für Skalierung. Nutze Default x1000.")
        return 1000.0
        
    # Wir nehmen den Median des Verhältnisses (robuster als Mittelwert)
    # Ratio = Echte_mm / AI_Wert
    ratios = rs_flat[mask] / (ai_flat[mask] + 1e-6)
    scale_factor = np.median(ratios)
    
    print(f"  -> Globaler Skalierungsfaktor ermittelt: {scale_factor:.4f}")
    return scale_factor

def create_pcd(rgb, depth, intr):
    h, w = depth.shape
    # Grid
    x_grid, y_grid = np.meshgrid(np.arange(w), np.arange(h))
    
    z = depth.flatten() / 1000.0 # mm -> Meter für Open3D
    x = x_grid.flatten()
    y = y_grid.flatten()
    
    # Filter
    mask = z > 0.01
    x, y, z = x[mask], y[mask], z[mask]
    
    # Projektion
    x_3d = (x - intr['cx']) * z / intr['fx']
    y_3d = (y - intr['cy']) * z / intr['fy']
    points = np.stack([x_3d, y_3d, z], axis=-1)
    
    # Farben
    colors = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB).reshape(-1, 3)
    colors = colors[mask] / 255.0
    
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd

def main():
    # 1. Aufnahme
    shots, intr = capture_sequence()
    if len(shots) < 2:
        print("Zu wenig Bilder für Multi-View (min. 2).")
        return

    # 2. Modell laden
    print(f"Lade DA3 ({MODEL_TYPE})...")
    model = DepthAnything3.from_pretrained(f"depth-anything/{MODEL_TYPE}").to(DEVICE)
    
    # Inputs vorbereiten
    pil_images = [Image.fromarray(cv2.cvtColor(s['rgb'], cv2.COLOR_BGR2RGB)) for s in shots]
    
    # 3. Inferenz (Batch - wichtig für Posen!)
    print("Berechne KI-Tiefe und Kamerabewegung...")
    res = model.inference(pil_images)
    
    # Daten aus Batch extrahieren
    batch_depth = res.depth # Tensor oder Numpy
    if isinstance(batch_depth, torch.Tensor): batch_depth = batch_depth.detach().cpu().numpy()
    
    batch_ext = res.extrinsics
    if batch_ext is not None and isinstance(batch_ext, torch.Tensor):
        batch_ext = batch_ext.detach().cpu().numpy()

    # 4. Globalen Faktor berechnen (Referenz: Bild 0)
    # Wir nehmen die AI-Tiefe von Bild 0 und die RS-Tiefe von Bild 0
    ref_ai = ensure_2d_depth(batch_depth[0], intr['height'], intr['width'])
    ref_rs = shots[0]['rs_depth']
    
    global_scale = calculate_global_scale(ref_ai, ref_rs)
    
    # 5. Zusammenfügen
    combined_pcd = o3d.geometry.PointCloud()
    
    print("Füge Wolken zusammen...")
    for i in range(len(shots)):
        # A) Tiefe skalieren
        raw_ai = ensure_2d_depth(batch_depth[i], intr['height'], intr['width'])
        
        # WICHTIG: Wir wenden NUR den Scale an, keinen Shift.
        # DA3 geht davon aus, dass 0 auch 0 Tiefe ist.
        metric_depth = raw_ai * global_scale
        
        # B) Pose holen & skalieren
        pose = np.eye(4)
        if batch_ext is not None:
            ext = batch_ext[i] # 3x4 oder 4x4
            ext = np.squeeze(ext)
            if ext.shape == (3, 4): ext = np.vstack([ext, [[0,0,0,1]]])
            
            try:
                # Extrinsics (World->Cam) invertieren zu Pose (Cam->World)
                pose = np.linalg.inv(ext)
                
                # DER FIX: Die Translation (Bewegung) muss auch skaliert werden!
                # pose[0:3, 3] ist der x,y,z Versatz Vektor
                pose[:3, 3] *= (global_scale / 1000.0) 
                # Hinweis: global_scale rechnet auf mm. 
                # Die Pose Translation muss in METERN sein für Open3D wenn create_pcd Meter nutzt.
                # Moment, create_pcd rechnet depth/1000 (Meter).
                # Also muss Translation auch in Metern sein.
                # global_scale konvertiert AI -> mm.
                # Also Translation * global_scale = mm -> / 1000 = Meter.
                
            except np.linalg.LinAlgError:
                print(f"Bild {i}: Pose defekt, nutze Identität.")

        # C) Punktwolke bauen
        pcd_local = create_pcd(shots[i]['rgb'], metric_depth, intr)
        
        # D) Transformieren
        # RealSense Koordinatensystem (Z vor) vs DA3 Extrinsics kann tricky sein.
        # Meistens passt es, da DA3 auf ähnlichen Daten trainiert ist.
        pcd_local.transform(pose)
        
        combined_pcd += pcd_local

    # 6. Anzeigen
    print(f"Fertig! {len(combined_pcd.points)} Punkte.")
    
    # Viewer Optimierungen
    combined_pcd.transform([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
    
    # Voxel Downsample (wichtig bei Multi-View, sonst laggt es)
    pcd_final = combined_pcd.voxel_down_sample(voxel_size=0.005) # 5mm Raster
    
    o3d.visualization.draw_geometries([pcd_final, o3d.geometry.TriangleMesh.create_coordinate_frame(0.2)])

if __name__ == "__main__":
    main()