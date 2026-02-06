# ==============================================================================
# 3D-OBJEKTINTERAKTION (V16 - FIX: INTERAKTION & REIHENFOLGE)
#
# VERSION: V16
# FIX: Stellt sicher, dass erst der Finger erkannt wird, dann die Objekte,
#      und DANN die Auswahl (Targeting) berechnet wird.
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

# --- Interaktion ---
POINTING_CONE_ANGLE_DEG = 10.0
TARGET_STICKINESS_FACTOR = 0.8
RAY_SMOOTHING_FACTOR = 0.7
RAY_TIMEOUT_FRAMES = 1
SHOW_POINTING_RAY = True
POINTING_RAY_LENGTH = 2.0
POINTING_RAY_COLOR = [1, 0, 0]

# --- 3D ---
MIN_POINTS_FOR_OBJECT_PCD = 50
REALSENSE_WIDTH = 640
REALSENSE_HEIGHT = 480
REALSENSE_FPS = 30

# ==============================================================================
# --- SETUP ---
# ==============================================================================
print(f"--- Start: V16 (Interaction Fix) ---")

# 1. Modelle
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

# 4. Vis
vis = o3d.visualization.VisualizerWithKeyCallback()
vis.create_window(window_name='V16: Interaction Fixed', width=640, height=480)
vis.add_geometry(o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=[0,0,0]))

# Globals
previous_geometries = []
smoothed_ray_origin, smoothed_ray_direction = None, None
frames_since_last_ray_update = 0
last_targeted_id = -1
u_coords, v_coords = np.meshgrid(np.arange(REALSENSE_WIDTH), np.arange(REALSENSE_HEIGHT))

# DA3 Transform
transform = Compose([
    Resize((518, 518)), 
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def run_da3_on_frame(color_img):
    img_rgb = cv2.cvtColor(color_img, cv2.COLOR_BGR2RGB) / 255.0
    img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() 
    img_tensor = transform(img_tensor).unsqueeze(0).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        preds = da3_model.model(img_tensor) 
        if isinstance(preds, dict): depth = preds.get('predicted_depth', preds.get('depth'))
        else: depth = preds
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
        # 1. Daten holen
        frames = pipeline.wait_for_frames()
        aligned_frames = align.process(frames)
        if not aligned_frames.get_color_frame() or not aligned_frames.get_depth_frame(): continue
        
        color_img = np.asanyarray(aligned_frames.get_color_frame().get_data())
        rs_depth = np.asanyarray(aligned_frames.get_depth_frame().get_data()).astype(np.float32) * depth_scale
        
        # 2. KI Inferenz
        da3_depth = run_da3_on_frame(color_img)
        yolo_res = model.predict(color_img, conf=YOLO_CONF_THRESHOLD, verbose=False, retina_masks=True)[0]
        
        # 3. HAND TRACKING (Zuerst machen, damit der Strahl da ist!)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(color_img, cv2.COLOR_BGR2RGB))
        hand_res = detector.detect(mp_img)
        
        current_ray_origin, current_pointing_direction = None, None
        
        if hand_res.hand_landmarks:
             lm = hand_res.hand_landmarks[0]
             tx, ty = int(lm[8].x * 640), int(lm[8].y * 480) # Tip
             mx, my = int(lm[5].x * 640), int(lm[5].y * 480) # MCP
             
             # Zeichnen
             cv2.arrowedLine(color_img, (mx, my), (tx, ty), (0,0,255), 3)
             
             if 0<=tx<640 and 0<=ty<480 and rs_depth[ty, tx] > 0.01:
                 # Wir nutzen RS Depth für den Finger (schnell & absolut)
                 p_tip = rs.rs2_deproject_pixel_to_point(depth_intrinsics, [tx, ty], rs_depth[ty, tx])
                 p_mcp = rs.rs2_deproject_pixel_to_point(depth_intrinsics, [mx, my], rs_depth[my, mx])
                 vec = np.array(p_tip) - np.array(p_mcp)
                 if np.linalg.norm(vec) > 0.01:
                     current_ray_origin = np.array(p_tip)
                     current_pointing_direction = vec / np.linalg.norm(vec)

        # Strahl glätten
        if current_ray_origin is not None:
            frames_since_last_ray_update = 0
            if smoothed_ray_origin is None: 
                smoothed_ray_origin, smoothed_ray_direction = current_ray_origin, current_pointing_direction
            else:
                smoothed_ray_origin = RAY_SMOOTHING_FACTOR*current_ray_origin + (1-RAY_SMOOTHING_FACTOR)*smoothed_ray_origin
                smoothed_ray_direction = RAY_SMOOTHING_FACTOR*current_pointing_direction + (1-RAY_SMOOTHING_FACTOR)*smoothed_ray_direction
                # Renormalize
                if np.linalg.norm(smoothed_ray_direction) > 0:
                     smoothed_ray_direction /= np.linalg.norm(smoothed_ray_direction)
        else:
            frames_since_last_ray_update += 1
            if frames_since_last_ray_update > RAY_TIMEOUT_FRAMES: smoothed_ray_origin = None

        # 4. OBJEKTE GENERIEREN (Noch nicht zeichnen!)
        object_list = []
        if yolo_res.masks:
            for i, (box, mask) in enumerate(zip(yolo_res.boxes, yolo_res.masks)):
                name = model.names[int(box.cls[0])]
                if name not in TARGET_CLASSES: continue
                
                contour = mask.xy[0].astype(np.int32)
                mask_img = np.zeros((REALSENSE_HEIGHT, REALSENSE_WIDTH), dtype=np.uint8)
                cv2.fillPoly(mask_img, [contour], 1)
                bool_mask = mask_img.astype(bool)
                
                # Hybrid Fusion
                rs_vals = rs_depth[bool_mask]
                valid_rs = rs_vals[(rs_vals > 0.1) & (rs_vals < 3.0)]
                if len(valid_rs) < 20: continue 

                median_meter = np.median(valid_rs)
                da3_vals = da3_depth[bool_mask]
                median_da3 = np.median(da3_vals)
                
                # Fallback Logic
                use_fallback = False
                scale = 1.0
                if median_da3 <= 0.001: use_fallback = True
                else:
                    scale = median_meter / (median_da3 + 1e-6)
                    if scale > 1000 or scale < 0.001: use_fallback = True

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                roi_mask = bool_mask[y1:y2, x1:x2]
                roi_u, roi_v = u_coords[y1:y2, x1:x2], v_coords[y1:y2, x1:x2]

                if use_fallback: roi_depth = rs_depth[y1:y2, x1:x2]
                else: roi_depth = (da3_depth * scale)[y1:y2, x1:x2]

                if not np.any(roi_mask): continue
                pts = deproject_vectorized(roi_depth, roi_mask, roi_u, roi_v, depth_intrinsics)
                
                if len(pts) > 20:
                    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
                    pcd.colors = o3d.utility.Vector3dVector(cv2.cvtColor(color_img[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)[roi_mask]/255.0)
                    pcd = pcd.voxel_down_sample(0.005)
                    try:
                        pcd, _ = pcd.remove_statistical_outlier(20, 1.5)
                        obb = pcd.get_oriented_bounding_box()
                        
                        # Fix get_extent
                        if hasattr(obb, 'get_extent'): dims = obb.get_extent()
                        else: dims = obb.extent 
                        
                        l, w, h = sorted(dims, reverse=True)
                        dim_txt = f"{l*100:.1f}x{w*100:.1f}x{h*100:.1f}cm"
                        
                        object_list.append({
                            'id': i, 'name': name, 'pcd': pcd, 'obb': obb, 
                            'center': obb.get_center(), 'dims': dim_txt, 'contour': contour
                        })
                    except: pass

        # 5. INTERAKTION (Ray vs Objects)
        target_id = -1
        best_score = float('inf')
        
        if smoothed_ray_origin is not None and smoothed_ray_direction is not None:
            min_cos = np.cos(np.deg2rad(POINTING_CONE_ANGLE_DEG))
            for o in object_list:
                vec = o['center'] - smoothed_ray_origin
                dist = np.linalg.norm(vec)
                if dist < 0.1: continue # Zu nah
                
                # Winkel berechnen
                vec_norm = vec / dist
                cos_angle = np.dot(smoothed_ray_direction, vec_norm)
                
                if cos_angle > min_cos:
                    # Score berechnen (Mischung aus Winkel und Distanz)
                    score = (1.0 - cos_angle) * dist
                    if o['id'] == last_targeted_id: score *= TARGET_STICKINESS_FACTOR
                    if score < best_score:
                        best_score = score
                        target_id = o['id']
        
        last_targeted_id = target_id

        # 6. VISUALISIERUNG (Jetzt zeichnen wir!)
        # Aufräumen
        for g in previous_geometries: vis.remove_geometry(g, False)
        previous_geometries.clear()

        # Strahl
        if smoothed_ray_origin is not None:
            line_pts = [smoothed_ray_origin, smoothed_ray_origin + smoothed_ray_direction * POINTING_RAY_LENGTH]
            line = o3d.geometry.LineSet(points=o3d.utility.Vector3dVector(line_pts), lines=o3d.utility.Vector2iVector([[0,1]]))
            line.colors = o3d.utility.Vector3dVector([POINTING_RAY_COLOR])
            vis.add_geometry(line, False); previous_geometries.append(line)

        # Objekte
        for o in object_list:
            is_tgt = (o['id'] == target_id)
            
            # 3D
            if is_tgt:
                o['pcd'].paint_uniform_color([1, 0.2, 0.2]) # Rot
                o['obb'].color = (1, 0, 0)
            else:
                # Originalfarben oder Grün
                o['obb'].color = (0, 1, 0)

            vis.add_geometry(o['pcd'], False); previous_geometries.append(o['pcd'])
            vis.add_geometry(o['obb'], False); previous_geometries.append(o['obb'])
            
            # 2D
            col = (0,0,255) if is_tgt else (0,255,0)
            cv2.drawContours(color_img, [o['contour']], -1, col, 2)
            
            lbl = f"{o['name']} [{o['dims']}]"
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            tx, ty = o['contour'][0][0], o['contour'][0][1] - 10
            cv2.rectangle(color_img, (tx, ty-th-4), (tx+tw, ty+4), (0,0,0), -1)
            cv2.putText(color_img, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
            
            if is_tgt:
                cv2.putText(color_img, f"TARGET: {o['name']}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

        cv2.imshow("V16: Fixed Interaction", color_img)
        vis.poll_events(); vis.update_renderer()
        if cv2.waitKey(1) == ord('q'): break

except Exception as e:
    import traceback
    traceback.print_exc()

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
    vis.destroy_window()