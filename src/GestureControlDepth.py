# ==============================================================================
# 3D-OBJEKTINTERAKTION (YOLO11 + DA3 + REALSENSE + ROBUST VISUALIZATION)
#
# VERSION: V15 (Final Fix für OBB Absturz)
# ZWECK: Behebt 'get_extent' Fehler, damit Objekte endlich sichtbar werden.
# ==============================================================================

import cv2
import numpy as np
import pyrealsense2 as rs
import open3d as o3d
from ultralytics import YOLO
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import torch
import torch.nn.functional as F
from torchvision.transforms import Compose, Resize, Normalize

# --- IMPORT PRÜFUNG ---
try:
    from depth_anything_3.api import DepthAnything3
except ImportError:
    print("FEHLER: 'depth_anything_3' fehlt.")
    exit()

# ==============================================================================
# --- KONFIGURATION ---
# ==============================================================================
YOLO_MODEL_PATH = "yolo11m-seg.pt" 
YOLO_CONF_THRESHOLD = 0.35 
DA3_MODEL_NAME = "depth-anything/DA3-BASE" 
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TARGET_CLASSES = [
    "cup", "bottle", "wine glass", "bowl", "spoon", "knife", "fork", 
    "cell phone", "remote", "keyboard", "mouse", "laptop",           
    "book", "scissors", "teddy bear", "toothbrush", "clock", "vase", 
    "backpack", "handbag", "suitcase", "orange", "apple", "banana", "tv"
]

REALSENSE_WIDTH = 640
REALSENSE_HEIGHT = 480
REALSENSE_FPS = 30

# ==============================================================================
# --- SETUP ---
# ==============================================================================
print(f"--- Start: V15 (Final OBB Fix) ---")

# 1. Modelle laden
model = YOLO(YOLO_MODEL_PATH, task='segment') 
da3_model = DepthAnything3.from_pretrained(DA3_MODEL_NAME).to(DEVICE).eval()

# 2. MediaPipe
MP_MODEL_PATH = 'hand_landmarker.task' 
base_options = python.BaseOptions(model_asset_path=MP_MODEL_PATH)
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1, min_hand_detection_confidence=0.5)
detector = vision.HandLandmarker.create_from_options(options)

# 3. RealSense
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, REALSENSE_WIDTH, REALSENSE_HEIGHT, rs.format.z16, REALSENSE_FPS)
config.enable_stream(rs.stream.color, REALSENSE_WIDTH, REALSENSE_HEIGHT, rs.format.bgr8, REALSENSE_FPS)
profile = pipeline.start(config)
depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
align = rs.align(rs.stream.color)
depth_intrinsics = profile.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()

# 4. Visualisierung
vis = o3d.visualization.VisualizerWithKeyCallback()
vis.create_window(window_name='V15: Final Output', width=640, height=480)
vis.add_geometry(o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=[0,0,0]))

# Globals
previous_geometries = []
u_coords, v_coords = np.meshgrid(np.arange(REALSENSE_WIDTH), np.arange(REALSENSE_HEIGHT))

# DA3 Transform
transform = Compose([
    Resize((518, 518)), 
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def run_da3_on_frame(color_img):
    img_rgb = cv2.cvtColor(color_img, cv2.COLOR_BGR2RGB) / 255.0
    img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() 
    # [1, 1, 3, 518, 518] shape fix
    img_tensor = transform(img_tensor).unsqueeze(0).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        preds = da3_model.model(img_tensor) 
        if isinstance(preds, dict):
            depth = preds.get('predicted_depth', preds.get('depth'))
        else:
            depth = preds
        
        depth = F.interpolate(depth, (REALSENSE_HEIGHT, REALSENSE_WIDTH), mode='bilinear', align_corners=False)
        depth = depth[0, 0] 
        
    return depth.cpu().numpy()

def deproject_vectorized(depth, mask, u, v, intr):
    z = depth[mask]
    x = (u[mask] - intr.ppx) * z / intr.fx
    y = (v[mask] - intr.ppy) * z / intr.fy
    return np.vstack((x, y, z)).T

# ==============================================================================
# --- LOOP ---
# ==============================================================================
try:
    while True:
        # 1. Capture
        frames = pipeline.wait_for_frames()
        aligned_frames = align.process(frames)
        if not aligned_frames.get_color_frame() or not aligned_frames.get_depth_frame(): continue
        
        color_img = np.asanyarray(aligned_frames.get_color_frame().get_data())
        rs_depth = np.asanyarray(aligned_frames.get_depth_frame().get_data()).astype(np.float32) * depth_scale
        
        # 2. DA3
        da3_depth = run_da3_on_frame(color_img)
        # Debug View (klein oben links im Bild einblenden oder extra Fenster)
        da3_vis = (da3_depth - da3_depth.min()) / (da3_depth.max() - da3_depth.min() + 1e-6)
        cv2.imshow("DEBUG: DA3", (da3_vis * 255).astype(np.uint8))

        # 3. YOLO
        yolo_res = model.predict(color_img, conf=YOLO_CONF_THRESHOLD, verbose=False, retina_masks=True)[0]
        
        # Vis Aufräumen
        for g in previous_geometries: vis.remove_geometry(g, False)
        previous_geometries.clear()

        # 4. Objekte
        if yolo_res.masks:
            for i, (box, mask) in enumerate(zip(yolo_res.boxes, yolo_res.masks)):
                name = model.names[int(box.cls[0])]
                if name not in TARGET_CLASSES: continue
                
                contour = mask.xy[0].astype(np.int32)
                mask_img = np.zeros((REALSENSE_HEIGHT, REALSENSE_WIDTH), dtype=np.uint8)
                cv2.fillPoly(mask_img, [contour], 1)
                bool_mask = mask_img.astype(bool)
                
                # Hybrid Logic
                rs_vals = rs_depth[bool_mask]
                valid_rs = rs_vals[(rs_vals > 0.1) & (rs_vals < 3.0)]
                
                if len(valid_rs) < 20: continue # Zu wenig echte Tiefe

                median_meter = np.median(valid_rs)
                da3_vals = da3_depth[bool_mask]
                median_da3 = np.median(da3_vals)
                
                # Fallback Logic
                use_fallback = False
                if median_da3 <= 0.001: use_fallback = True
                else:
                    scale = median_meter / (median_da3 + 1e-6)
                    if scale > 1000 or scale < 0.001: use_fallback = True

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                roi_mask = bool_mask[y1:y2, x1:x2]
                roi_u, roi_v = u_coords[y1:y2, x1:x2], v_coords[y1:y2, x1:x2]

                if use_fallback:
                    roi_depth = rs_depth[y1:y2, x1:x2]
                else:
                    roi_depth = (da3_depth * scale)[y1:y2, x1:x2]

                if not np.any(roi_mask): continue
                pts = deproject_vectorized(roi_depth, roi_mask, roi_u, roi_v, depth_intrinsics)
                
                if len(pts) > 20:
                    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
                    pcd.colors = o3d.utility.Vector3dVector(cv2.cvtColor(color_img[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)[roi_mask]/255.0)
                    pcd = pcd.voxel_down_sample(0.005)
                    
                    try:
                        pcd, _ = pcd.remove_statistical_outlier(20, 1.5)
                        
                        obb = pcd.get_oriented_bounding_box()
                        obb.color = (0, 1, 0)
                        
                        # --- DER FIX FÜR DEN FEHLER ---
                        # Wir prüfen, welche Methode existiert
                        if hasattr(obb, 'get_extent'):
                            dims = obb.get_extent()
                        else:
                            dims = obb.extent # Alte/Andere Open3D Version
                        
                        l, w, h = sorted(dims, reverse=True)
                        dim_txt = f"{l*100:.1f}x{w*100:.1f}x{h*100:.1f}cm"
                        
                        vis.add_geometry(pcd, False); previous_geometries.append(pcd)
                        vis.add_geometry(obb, False); previous_geometries.append(obb)
                        
                        cv2.drawContours(color_img, [contour], -1, (0,255,0), 2)
                        cv2.putText(color_img, f"{name} {dim_txt}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
                        
                    except Exception as e:
                        # Fehler nur einmal ausgeben, nicht spammen
                        print(f"Fehler bei OBB Berechnung für {name}: {e}")

        # 5. Hand
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(color_img, cv2.COLOR_BGR2RGB))
        hand_res = detector.detect(mp_img)
        if hand_res.hand_landmarks:
             lm = hand_res.hand_landmarks[0]
             tx, ty = int(lm[8].x * 640), int(lm[8].y * 480)
             cv2.circle(color_img, (tx, ty), 5, (0,0,255), -1)

        cv2.imshow("V15: Main View", color_img)
        vis.poll_events(); vis.update_renderer()
        if cv2.waitKey(1) == ord('q'): break

except Exception as e:
    import traceback
    traceback.print_exc()

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
    vis.destroy_window()