import pyrealsense2 as rs
import numpy as np
import cv2
import torch
import open3d as o3d
from PIL import Image
from depth_anything_3.api import DepthAnything3
import time

# --- KONFIGURATION ---
MODEL_TYPE = "DA3-BASE"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Aufnahme-Einstellungen
KEYFRAME_INTERVAL = 5   # Jeden 5. Frame für 3D nutzen
MAX_KEYFRAMES = 300     # Max. Frames für 3D
ENABLE_VIDEO_FILE = True # Setze auf False, falls es immer noch hängt!
VIDEO_FILENAME = "scan_reference.avi" # .avi mit MJPG ist viel schneller als mp4

def ensure_2d_depth(depth_data, target_h, target_w):
    """ Hilfsfunktion: Zwingt Tiefe in 2D Format """
    if isinstance(depth_data, torch.Tensor):
        depth_data = depth_data.detach().cpu().numpy()
    depth_data = np.squeeze(depth_data)
    
    if depth_data.ndim == 3:
        # Intelligente Kanal-Wahl
        if depth_data.shape[0] < depth_data.shape[1]: depth_data = depth_data[0, :, :]
        else: depth_data = depth_data[:, :, 0]
            
    if depth_data.shape[:2] != (target_h, target_w):
        depth_data = cv2.resize(depth_data, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    return depth_data

def record_video_stream():
    print("Initialisiere Kamera...")
    pipeline = rs.pipeline()
    config = rs.config()
    # Wir nutzen 30fps. Falls dein PC langsam ist, stelle hier auf 15.
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    align = rs.align(rs.stream.color)
    
    pipeline.start(config)
    
    keyframes = []
    intrinsics_dict = None
    recording = False
    frame_counter = 0
    
    video_writer = None
    
    try:
        # Warmlaufen lassen
        print("Kamera läuft warm...")
        for _ in range(15): pipeline.wait_for_frames()

        while True:
            # Timeout erhöht auf 10s (falls mal ein Ruckler ist)
            frames = pipeline.wait_for_frames(timeout_ms=10000)
            aligned_frames = align.process(frames)
            
            color_frame = aligned_frames.get_color_frame()
            depth_frame = aligned_frames.get_depth_frame()
            if not color_frame or not depth_frame: continue
            
            # Intrinsics & Video Setup beim ersten Frame
            if intrinsics_dict is None:
                intr = color_frame.profile.as_video_stream_profile().get_intrinsics()
                intrinsics_dict = {
                    'width': intr.width, 'height': intr.height,
                    'fx': intr.fx, 'fy': intr.fy,
                    'cx': intr.ppx, 'cy': intr.ppy
                }
                if ENABLE_VIDEO_FILE:
                    # MJPG ist extrem schnell und CPU-freundlich
                    fourcc = cv2.VideoWriter_fourcc(*'MJPG')
                    video_writer = cv2.VideoWriter(VIDEO_FILENAME, fourcc, 30.0, (intr.width, intr.height))
            
            img_bgr = np.asanyarray(color_frame.get_data())
            depth_mm = np.asanyarray(depth_frame.get_data())
            
            # --- AUFNAHME LOGIK ---
            if recording:
                # 1. Video schreiben (nur wenn aktiviert)
                if video_writer is not None:
                    video_writer.write(img_bgr)
                
                # 2. Keyframe speichern (für 3D)
                if frame_counter % KEYFRAME_INTERVAL == 0:
                    # Wir kopieren das Array (.copy()), damit der Speicher entkoppelt ist
                    keyframes.append({'rgb': img_bgr.copy(), 'rs_depth': depth_mm.copy()})
                    
                    # Kleines Feedback in Konsole (ohne Zeilenumbruch für Performance)
                    print(f"\rAufnahme: {len(keyframes)}/{MAX_KEYFRAMES} Keyframes", end="")

                frame_counter += 1
                
                if len(keyframes) >= MAX_KEYFRAMES:
                    print("\nSpeicher voll. Stoppe Aufnahme.")
                    recording = False

            # --- VISUALISIERUNG ---
            # Nur jedes 2. Bild anzeigen um CPU zu sparen
            if frame_counter % 2 == 0 or not recording:
                disp = img_bgr.copy()
                color = (0, 0, 255) if recording else (255, 0, 0)
                status = "REC" if recording else "PAUSE"
                
                cv2.putText(disp, f"{status} [{len(keyframes)}]", (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                
                # Roter Punkt
                if recording: cv2.circle(disp, (disp.shape[1]-30, 30), 10, (0, 0, 255), -1)

                cv2.imshow("Scanner [R=Rec, Q=Stop]", disp)
            
            key = cv2.waitKey(1)
            if key == ord('q'):
                break
            elif key == ord('r'):
                recording = not recording
                if recording: print("\nStarte Aufnahme...")
                else: print("\nPause.")

    except RuntimeError as e:
        print(f"\n[FEHLER] Kamera-Verbindung verloren: {e}")
        
    finally:
        print("\nBeende Kamera...")
        pipeline.stop()
        if video_writer is not None:
            video_writer.release()
            print(f"Referenzvideo gespeichert: {VIDEO_FILENAME}")
        cv2.destroyAllWindows()
        
    return keyframes, intrinsics_dict

def calculate_global_scale(ai_depth_rel, rs_depth_mm):
    """ Skalierungsfaktor ermitteln """
    ai_flat = ai_depth_rel.flatten()
    rs_flat = rs_depth_mm.flatten().astype(np.float32)
    
    # Strengere Maske: Nur sehr sichere Werte (30cm bis 1.5m)
    mask = (rs_flat > 300) & (rs_flat < 1500)
    if np.sum(mask) < 500: return 1000.0
        
    ratios = rs_flat[mask] / (ai_flat[mask] + 1e-6)
    return np.median(ratios)

def create_pcd(rgb, depth_meters, intr):
    h, w = depth_meters.shape
    x_grid, y_grid = np.meshgrid(np.arange(w), np.arange(h))
    
    z = depth_meters.flatten()
    x = x_grid.flatten()
    y = y_grid.flatten()
    
    # Filter: Alles was weiter weg ist als 2m löschen (Hintergrundrauschen)
    mask = (z > 0.05) & (z < 2.0)
    x, y, z = x[mask], y[mask], z[mask]
    
    x_3d = (x - intr['cx']) * z / intr['fx']
    y_3d = (y - intr['cy']) * z / intr['fy']
    points = np.stack([x_3d, y_3d, z], axis=-1)
    
    colors = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB).reshape(-1, 3)
    colors = colors[mask] / 255.0
    
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd

def main():
    frames, intr = record_video_stream()
    
    if len(frames) < 2:
        print("Zu wenig Frames aufgenommen.")
        return

    print(f"\n--- Verarbeite {len(frames)} Keyframes ---")
    
    print("Lade KI-Modell...")
    model = DepthAnything3.from_pretrained(f"depth-anything/{MODEL_TYPE}").to(DEVICE)
    
    pil_images = [Image.fromarray(cv2.cvtColor(f['rgb'], cv2.COLOR_BGR2RGB)) for f in frames]
    
    print("Berechne Tiefe & Pfad...")
    with torch.no_grad():
        results = model.inference(pil_images)
    
    # Extraktion sicher machen
    batch_depth = results.depth
    if isinstance(batch_depth, torch.Tensor): batch_depth = batch_depth.detach().cpu().numpy()
    
    batch_ext = results.extrinsics
    if batch_ext is not None and isinstance(batch_ext, torch.Tensor):
        batch_ext = batch_ext.detach().cpu().numpy()

    # Scale berechnen
    print("Kalibriere Maßstab...")
    ref_ai = ensure_2d_depth(batch_depth[0], intr['height'], intr['width'])
    global_scale = calculate_global_scale(ref_ai, frames[0]['rs_depth'])
    print(f"-> Scale-Faktor: {global_scale:.2f}")

    combined_pcd = o3d.geometry.PointCloud()
    
    print("Erstelle 3D-Welt...")
    for i in range(len(frames)):
        raw_ai = ensure_2d_depth(batch_depth[i], intr['height'], intr['width'])
        depth_meters = (raw_ai * global_scale) / 1000.0
        
        pose = np.eye(4)
        if batch_ext is not None:
            ext = batch_ext[i]
            ext = np.squeeze(ext)
            if ext.shape == (3, 4): ext = np.vstack([ext, [[0,0,0,1]]])
            try:
                pose = np.linalg.inv(ext)
                pose[:3, 3] *= (global_scale / 1000.0) 
            except: pass

        pcd = create_pcd(frames[i]['rgb'], depth_meters, intr)
        pcd.transform(pose)
        combined_pcd += pcd

    print(f"Fertig! Zeige {len(combined_pcd.points)} Punkte.")
    
    # Filter
    pcd_final = combined_pcd.voxel_down_sample(voxel_size=0.005) 
    
    # Statistische Ausreißer entfernen (macht das Modell viel sauberer!)
    pcd_final, _ = pcd_final.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    
    # Drehung für Ansicht
    pcd_final.transform([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
    
    o3d.visualization.draw_geometries([pcd_final, o3d.geometry.TriangleMesh.create_coordinate_frame(0.1)],
                                      window_name="3D Scan Result")

if __name__ == "__main__":
    main()