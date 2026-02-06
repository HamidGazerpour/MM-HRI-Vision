# ==============================================================================
# 3D-OBJEKTINTERAKTION (YOLO11 + OBB + MEDIAPIPE + PCA MESSUNG)
#
#
# ==============================================================================

import cv2
import numpy as np
import pyrealsense2 as rs
import open3d as o3d
from ultralytics import YOLO
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import torch
from depth_anything_3.api import DepthAnything3
import trimesh.transformations as tra 
from GraspGen.grasp_gen.grasp_server import GraspGenSampler, load_grasp_cfg
from GraspGen.grasp_gen.utils.point_cloud_utils import point_cloud_outlier_removal
# ==============================================================================
# --- 1. KONFIGURATIONSPARAMETER ---
# ==============================================================================

# --- YOLO11 ---
YOLO_MODEL_PATH = "yolo11m-seg.pt" 
YOLO_CONF_THRESHOLD = 0.45

# --- MediaPipe ---
MP_MODEL_PATH = 'hand_landmarker.task' 
HAND_NUM = 1
HAND_MIN_CONF = 0.5

# --- FILTER-KLASSEN ---
TARGET_CLASSES = [
    "cup", "bottle", "wine glass", "bowl", "spoon", "knife", "fork", 
    "cell phone", "remote", "keyboard", "mouse", "laptop",           
    "book", "scissors", "teddy bear", "toothbrush", "clock", "vase", 
    "backpack", "handbag", "suitcase", "orange", "apple", "banana", "tv"
]

# --- Kamera ---
REALSENSE_WIDTH = 640
REALSENSE_HEIGHT = 480
REALSENSE_FPS = 30

# --- Interaktion ---
POINTING_CONE_ANGLE_DEG = 20.0  
TARGET_STICKINESS_FACTOR = 0.8

# --- 3D-Verarbeitung ---
MIN_POINTS_FOR_OBJECT_PCD = 40
VOXEL_DOWN_SAMPLE_SIZE = 0.005 # Verfeinert für PCA (war 0.010)
STATISTICAL_OUTLIER_STD_RATIO = 0.5 # Etwas strenger (war 1.2)
STATISTICAL_OUTLIER_NB_NEIGHBORS = 40
MIN_OBJ_DEPTH_CLIP_M = 0.10
FALLBACK_MAX_OBJ_DEPTH_M = 2.5

# --- MESS-KONFIGURATION (NEU) ---
PERCENTILE_CUT = 5.0  # Perzentil für PCA-Messung

# --- Visualisierung ---
SHOW_POINTING_RAY = True
POINTING_RAY_LENGTH = 2.0
POINTING_RAY_COLOR = [1, 0, 0] # Rot
RAY_SMOOTHING_FACTOR = 0.7
RAY_TIMEOUT_FRAMES = 1

# --- GraspGen ---
GRIPPER_CONFIG_PATH = "src/GraspGenModels/checkpoints/graspgen_robotiq_2f_140.yml"
GRASP_THRESHOLD = 0.9 # Nur Grasps anzeigen, die besser als dieser Schwelle sind
NUM_GRASPS_TO_SHOW = 1 # Wie viele grüne Greifer sollen angezeigt werden?

# ==============================================================================
# --- 2. HILFSFUNKTIONEN ---
# ==============================================================================

def deproject_depth_to_points_vectorized(depth_image_m, mask, u_coords_full, v_coords_full, intrinsics):
    valid_d = depth_image_m[mask]
    valid_u = u_coords_full[mask]
    valid_v = v_coords_full[mask]
    points_x = (valid_u - intrinsics.ppx) * valid_d / intrinsics.fx
    points_y = (valid_v - intrinsics.ppy) * valid_d / intrinsics.fy
    points_z = valid_d
    return np.vstack((points_x, points_y, points_z)).T

def compute_dimensions_pca(pcd, percentile_cut=2.0):
    """
    Berechnet die Dimensionen mittels PCA und Perzentilen (V23 Logik).
    """
    pts = np.asarray(pcd.points)
    if len(pts) < 10: return 0, 0, 0, None, None

    # 1. Zentrieren
    mean = np.mean(pts, axis=0)
    centered_pts = pts - mean

    # 2. PCA (Hauptachsen finden)
    cov = np.cov(centered_pts.T)
    eigenvalues, eigenvectors = np.linalg.eig(cov)

    # 3. Rotieren
    aligned_pts = np.dot(centered_pts, eigenvectors)

    # 4. Dimensionen messen (ohne Ausreißer)
    lower = np.percentile(aligned_pts, percentile_cut, axis=0)
    upper = np.percentile(aligned_pts, 100 - percentile_cut, axis=0)
    
    dims = upper - lower # [dim_x, dim_y, dim_z]
    
    # Sortieren: Längste Kante zuerst
    sorted_dims = sorted(dims, reverse=True)
    
    # Rückgabe: L, B, H in cm
    return sorted_dims[0]*100, sorted_dims[1]*100, sorted_dims[2]*100, eigenvectors, mean

def estimate_depth(da3_depth_map, bbox):
    """
    Schätzt die 'Dicke' bzw. Tiefe eines Objekts basierend auf der DA3 Map.
    
    Args:
        da3_depth_map (numpy.ndarray): Die komplette Tiefenkarte von DA3.
        bbox (list): [x1, y1, x2, y2] Koordinaten der Bounding Box.
        
    Returns:
        float: Ein Schätzwert für die Dicke/Struktur (Relativwert).
    """
    x1, y1, x2, y2 = map(int, bbox)
    h, w = da3_depth_map.shape
    
    # Sicherheitscheck: Koordinaten im Bild behalten
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    
    if x2 <= x1 or y2 <= y1:
        return 0.0

    # Region ausschneiden
    roi = da3_depth_map[y1:y2, x1:x2]
    
    # Berechnung der relativen "Dicke"
    # Wir nehmen an: Dicke = Variation der Tiefe im Objekt (Vordergrund vs. Hintergrund/Rand)
    # 95. Perzentil (tiefster Punkt) - 5. Perzentil (höchster Punkt)
    try:
        val_high = np.percentile(roi, 95)
        val_low = np.percentile(roi, 5)
        thickness_score = val_high - val_low
    except IndexError:
        return 0.0
        
    return thickness_score

def grasps_to_o3d_lineset(grasp_matrices, gripper_width=0.08, depth=0.04, color=[0, 1, 0]):
    """
    Konvertiert eine Liste von 4x4 Grasp-Matrizen in ein Open3D LineSet (Visualisierung).
    """
    if len(grasp_matrices) == 0:
        return None

    points = []
    lines = []
    
    # Lokale Greifer-Geometrie (U-Form) im Ursprung definieren
    # Annahme: Franka Panda Gripper -> Z ist Approach, Y ist Breite/Finger-Achse
    # Basis-Punkte relativ zum Grasp-Center (0,0,0)
    w = gripper_width / 2
    d = depth
    
    # Lokale Punkte: [Left, Right, Left_Back, Right_Back, Center_Back]
    local_pts = np.array([
        [0, -w,  0],  # 0: Linker Finger vorn
        [0,  w,  0],  # 1: Rechter Finger vorn
        [0, -w, -d],  # 2: Linker Finger hinten
        [0,  w, -d],  # 3: Rechter Finger hinten
        [0,  0, -d],  # 4: Mitte hinten (Verbindung)
        [0,  0,  0],  # 5: Grasp Center
    ])

    for i, mat in enumerate(grasp_matrices):
        # Matrix anwenden: T * P
        # mat ist 4x4, local_pts ist Nx3 -> wir brauchen homogene Koordinaten
        ones = np.ones((len(local_pts), 1))
        pts_hom = np.hstack((local_pts, ones)) # Nx4
        
        # Transformieren (Matrix-Multiplikation)
        # Transponieren für korrekte Multiplikation: (Mat @ vec)
        transformed_hom = (mat @ pts_hom.T).T 
        
        transformed_pts = transformed_hom[:, :3] # Zurück zu XYZ
        
        start_idx = len(points)
        points.extend(transformed_pts)
        
        # Linienindizes hinzufügen (Offset beachten)
        # L-Finger: 0->2
        lines.append([start_idx+0, start_idx+2])
        # R-Finger: 1->3
        lines.append([start_idx+1, start_idx+3])
        # Balken hinten: 2->4, 4->3
        lines.append([start_idx+2, start_idx+4])
        lines.append([start_idx+4, start_idx+3])
        # Kleiner Indikator zum Center: 4->5
        lines.append([start_idx+4, start_idx+5])

    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(np.array(points))
    line_set.lines = o3d.utility.Vector2iVector(np.array(lines))
    line_set.paint_uniform_color(color)
    
    return line_set

# ==============================================================================
# --- 3. INITIALISIERUNGEN ---
# ==============================================================================

print("--- Start: V24 (V17 Features + V23 Genauigkeit) ---")
model = YOLO(YOLO_MODEL_PATH, task='segment') 

print(f"Lade MediaPipe Modell: {MP_MODEL_PATH}")
base_options = python.BaseOptions(model_asset_path=MP_MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=HAND_NUM,
    min_hand_detection_confidence=HAND_MIN_CONF,
    min_hand_presence_confidence=HAND_MIN_CONF,
    min_tracking_confidence=HAND_MIN_CONF
)
detector = vision.HandLandmarker.create_from_options(options)

pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, REALSENSE_WIDTH, REALSENSE_HEIGHT, rs.format.z16, REALSENSE_FPS)
config.enable_stream(rs.stream.color, REALSENSE_WIDTH, REALSENSE_HEIGHT, rs.format.bgr8, REALSENSE_FPS)

# --- REALSENSE FILTER SETUP (NEU) ---
spatial = rs.spatial_filter()
temporal = rs.temporal_filter() # Wichtig gegen Springen der Werte

profile = pipeline.start(config)
depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
align = rs.align(rs.stream.color)
depth_intrinsics = profile.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()

# --- OPEN3D SETUP ---
vis = o3d.visualization.VisualizerWithKeyCallback()
vis.create_window(window_name='YOLO11 + MP Tasks V24', width=REALSENSE_WIDTH, height=REALSENSE_HEIGHT)

opt = vis.get_render_option()
opt.light_on = False 
opt.point_size = 5.0  
opt.background_color = np.asarray([0.1, 0.1, 0.1]) 

axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2, origin=[0,0,0])
vis.add_geometry(axis)

ctr = vis.get_view_control()
ctr.set_front([0, 0, -1]) 
ctr.set_lookat([0, 0, 1.0]) 
ctr.set_up([0, -1, 0])      
ctr.set_zoom(0.4)           

previous_geometries = []
targeted_object_info_global = None
smoothed_ray_origin, smoothed_ray_direction = None, None
frames_since_last_ray_update = 0
last_targeted_id = -1

u_coords_full_img, v_coords_full_img = np.meshgrid(np.arange(REALSENSE_WIDTH), np.arange(REALSENSE_HEIGHT))

#--- DEPTH ANYTHING 3 INITIALISIERUNG ---
print("--- Lade Depth Anything 3 ---")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Model laden (da3base)
da3_model = DepthAnything3.from_pretrained("depth-anything/da3metric-large")
da3_model = da3_model.to(device=DEVICE)
# Warmup (optional, um den ersten Lag zu vermeiden)
print("DA3 Modell geladen und bereit.")
print("--- Hauptschleife gestartet ---")

print("--- Initialisiere GraspGen ---")
try:
    grasp_cfg = load_grasp_cfg(GRIPPER_CONFIG_PATH)
    # Den Sampler instanziieren (wie im Demo-Code)
    grasp_sampler = GraspGenSampler(grasp_cfg)
    print("GraspGen Sampler geladen.")
except Exception as e:
    print(f"FEHLER beim Laden von GraspGen: {e}")
    grasp_sampler = None

# ==============================================================================
# --- 4. HAUPTSCHLEIFE ---
# ==============================================================================
try:
    while True:
        # --- 0. Aufräumen ---
        for geom in previous_geometries:
            vis.remove_geometry(geom, False)
        previous_geometries.clear()
        
        targeted_object_info_for_frame = None
        current_ray_origin, current_pointing_direction = None, None

        # --- 1. Kamera & Filter ---
        frames = pipeline.wait_for_frames()
        aligned_frames = align.process(frames)
        
        color_frame = aligned_frames.get_color_frame()
        depth_frame_aligned = aligned_frames.get_depth_frame()
        
        if not color_frame or not depth_frame_aligned: continue

        # --- FILTER ANWENDEN (NEU) ---
        depth_frame_filtered = spatial.process(depth_frame_aligned)
        depth_frame_filtered = temporal.process(depth_frame_filtered)
        
        color_image = np.asanyarray(color_frame.get_data())
        # Wir nutzen jetzt das gefilterte Tiefenbild
        depth_image_m = np.asanyarray(depth_frame_filtered.get_data()).astype(np.float32) * depth_scale

        # --- 2. YOLO11 Prediction ---
        results = model.predict(source=color_image, conf=YOLO_CONF_THRESHOLD, verbose=False, retina_masks=True)
        
        # --- 2.5. DA3 Tiefenschätzung ---
        da3_input = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
        with torch.no_grad():
            da3_prediction = da3_model.inference([da3_input])
        da3_raw = da3_prediction.depth[0]
        focal_length = (depth_intrinsics.fx + depth_intrinsics.fy) / 2
        da3_map_meters = da3_raw * focal_length / 300.0

        # --- 3. Hand Tracking ---
        image_rgb = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        detection_result = detector.detect(mp_image)
        
        if detection_result.hand_landmarks:
            hand_landmarks = detection_result.hand_landmarks[0]
            idx_tip = hand_landmarks[8]
            idx_mcp = hand_landmarks[5]
            
            tx, ty = int(idx_tip.x * REALSENSE_WIDTH), int(idx_tip.y * REALSENSE_HEIGHT)
            mx, my = int(idx_mcp.x * REALSENSE_WIDTH), int(idx_mcp.y * REALSENSE_HEIGHT)
            
            # Zeichnen
            for lm in hand_landmarks:
                lx, ly = int(lm.x * REALSENSE_WIDTH), int(lm.y * REALSENSE_HEIGHT)
                cv2.circle(color_image, (lx, ly), 3, (0, 255, 255), -1)

            if 0 <= ty < REALSENSE_HEIGHT and 0 <= tx < REALSENSE_WIDTH and 0 <= my < REALSENSE_HEIGHT and 0 <= mx < REALSENSE_WIDTH:
                cv2.arrowedLine(color_image, (mx, my), (tx, ty), (0, 0, 255), 3)
                
                if depth_image_m[ty, tx] > 0.01:
                    p_tip = np.array(rs.rs2_deproject_pixel_to_point(depth_intrinsics, [tx, ty], depth_image_m[ty, tx]))
                    p_mcp = np.array(rs.rs2_deproject_pixel_to_point(depth_intrinsics, [mx, my], depth_image_m[my, mx]))
                    
                    current_ray_origin = p_tip
                    vec = p_tip - p_mcp
                    if np.linalg.norm(vec) > 0.01:
                        current_pointing_direction = vec / np.linalg.norm(vec)
                    else:
                        current_pointing_direction = None

        # --- 4. Zeigestrahl ---
        if current_ray_origin is not None and current_pointing_direction is not None:
            frames_since_last_ray_update = 0
            if smoothed_ray_origin is None:
                smoothed_ray_origin, smoothed_ray_direction = current_ray_origin, current_pointing_direction
            else:
                smoothed_ray_origin = RAY_SMOOTHING_FACTOR*current_ray_origin + (1-RAY_SMOOTHING_FACTOR)*smoothed_ray_origin
                smoothed_ray_direction = RAY_SMOOTHING_FACTOR*current_pointing_direction + (1-RAY_SMOOTHING_FACTOR)*smoothed_ray_direction
                if np.linalg.norm(smoothed_ray_direction) > 0:
                    smoothed_ray_direction /= np.linalg.norm(smoothed_ray_direction)
        else:
            frames_since_last_ray_update += 1
            if frames_since_last_ray_update > RAY_TIMEOUT_FRAMES:
                smoothed_ray_origin, smoothed_ray_direction = None, None

        if SHOW_POINTING_RAY and smoothed_ray_origin is not None and smoothed_ray_direction is not None:
            ray_end = smoothed_ray_origin + smoothed_ray_direction * POINTING_RAY_LENGTH
            points = [smoothed_ray_origin, ray_end]
            lines = [[0, 1]]
            colors = [POINTING_RAY_COLOR]
            line_set = o3d.geometry.LineSet(points=o3d.utility.Vector3dVector(points), lines=o3d.utility.Vector2iVector(lines))
            line_set.colors = o3d.utility.Vector3dVector(colors)
            vis.add_geometry(line_set, False)
            previous_geometries.append(line_set)

        # --- 5. Objektverarbeitung ---
        object_details = []
        if results[0].boxes is not None and results[0].masks is not None:
            color_image_rgb = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
            
            for i, (box, mask_obj) in enumerate(zip(results[0].boxes, results[0].masks)):
                cls_id = int(box.cls[0])
                obj_name = model.names[cls_id]
                if obj_name not in TARGET_CLASSES: continue
                
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                if x1>=x2 or y1>=y2: continue
                
                if mask_obj.xy is None or len(mask_obj.xy) == 0: continue
                contour = mask_obj.xy[0].astype(np.int32)
                
                full_mask = np.zeros((REALSENSE_HEIGHT, REALSENSE_WIDTH), dtype=np.uint8)
                cv2.fillPoly(full_mask, [contour], 1)
                
                # --- NEU: EROSION (Rand entfernen) ---
                kernel = np.ones((3,3), np.uint8)
                eroded_mask = cv2.erode(full_mask, kernel, iterations=1)
                bool_mask = eroded_mask.astype(bool)

                masked_depths = depth_image_m[bool_mask]
                valid_depths = masked_depths[(masked_depths > MIN_OBJ_DEPTH_CLIP_M) & (masked_depths < FALLBACK_MAX_OBJ_DEPTH_M)]
                if len(valid_depths) < MIN_POINTS_FOR_OBJECT_PCD: continue

                median_d = np.median(valid_depths)
                # Clipping um Median +/- 10
                final_mask = bool_mask & (depth_image_m > (median_d - 0.1)) & (depth_image_m < (median_d + 0.1))

                roi_depth = depth_image_m[y1:y2, x1:x2]
                roi_mask = final_mask[y1:y2, x1:x2]
                roi_u = u_coords_full_img[y1:y2, x1:x2]
                roi_v = v_coords_full_img[y1:y2, x1:x2]
                
                if not np.any(roi_mask): continue
                points = deproject_depth_to_points_vectorized(roi_depth, roi_mask, roi_u, roi_v, depth_intrinsics)
                
                if len(points) > MIN_POINTS_FOR_OBJECT_PCD:
                    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
                    pcd.colors = o3d.utility.Vector3dVector(color_image_rgb[y1:y2, x1:x2][roi_mask] / 255.0)
                    if VOXEL_DOWN_SAMPLE_SIZE > 0: pcd = pcd.voxel_down_sample(VOXEL_DOWN_SAMPLE_SIZE)
                    
                    if len(pcd.points) > MIN_POINTS_FOR_OBJECT_PCD:
                        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=STATISTICAL_OUTLIER_NB_NEIGHBORS, std_ratio=STATISTICAL_OUTLIER_STD_RATIO)
                        
                        try:
                            # --- NEU: PCA MESSUNG STATT EINFACHER OBB ---
                            len_cm, wid_cm, height_cm, eigenvectors, center = compute_dimensions_pca(pcd, percentile_cut=PERCENTILE_CUT)
                            
                            # Original OBB für Box-Visualisierung behalten (oder PCA-Box nutzen)
                            obb = pcd.get_oriented_bounding_box() 
                            # center = obb.get_center() # PCA liefert genaueres Center
                            
                            pts_np = np.asarray(pcd.points)
                            min_dist_m = np.min(pts_np[:, 2]) 
                            
                            object_details.append({
                                'pcd': pcd, 'obb': obb, 'center': center, 
                                'name': obj_name, 'id': i, 'contour': contour, 
                                'conf': float(box.conf[0]), 
                                'dist_m': min_dist_m,
                                'len_cm': len_cm, 'wid_cm': wid_cm, 'h_cm': height_cm
                            })
                        except Exception as e: pass

        # --- 6. Auswahl ---
        target_id = -1
        best_score = float('inf')
        
        if smoothed_ray_origin is not None and smoothed_ray_direction is not None:
            min_cos = np.cos(np.deg2rad(POINTING_CONE_ANGLE_DEG))
            for obj in object_details:
                if obj['name'] == 'dining table': continue
                vec = obj['center'] - smoothed_ray_origin
                dist = np.linalg.norm(vec)
                if dist < 0.05: continue
                cos_angle = np.dot(smoothed_ray_direction, vec/dist)
                if cos_angle > min_cos:
                    score = (1.0 - cos_angle) * dist
                    if obj['id'] == last_targeted_id: score *= TARGET_STICKINESS_FACTOR
                    if score < best_score:
                        best_score = score
                        target_id = obj['id']
        last_targeted_id = target_id

        # --- 7. Visualisierung ---
        for obj in object_details:
            is_targeted = (obj['id'] == target_id)
            
            # Werte aus PCA-Messung nehmen
            length_cm = obj['len_cm']
            width_cm = obj['wid_cm']
            height_cm = obj['h_cm']

            if is_targeted:
                pcd_vis = o3d.geometry.PointCloud(obj['pcd'])
                pcd_vis.paint_uniform_color([1, 0.1, 0.1]) 
                targeted_object_info_for_frame = obj
                targeted_object_info_global = obj
            else:
                pcd_vis = obj['pcd']
            
            vis.add_geometry(pcd_vis, False)
            previous_geometries.append(pcd_vis)
            
            box_color = [1, 0, 0] if is_targeted else [0, 1, 0]
            obj['obb'].color = box_color 
            vis.add_geometry(obj['obb'], False)
            previous_geometries.append(obj['obb'])
            
            if is_targeted:
                axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=[0,0,0])
                axis.rotate(obj['obb'].R, center=[0,0,0])
                axis.translate(obj['center'])
                vis.add_geometry(axis, False)
                previous_geometries.append(axis)

                # --- GRASPGEN INFERENCE ---
                if grasp_sampler is not None:
                    # 1. Daten vorbereiten
                    pts_raw = np.asarray(obj['pcd'].points).astype(np.float32)
                    
                    if len(pts_raw) > 50:
                        try:
                            # 2. ZENTRIEREN (WICHTIG für Modell-Performance!)
                            # Berechne den Mittelpunkt (Centroid)
                            centroid = np.mean(pts_raw, axis=0)
                            
                            # Verschiebe Punkte in den Ursprung (0,0,0)
                            pts_centered = pts_raw - centroid
                            
                            # 3. OUTLIER REMOVAL (Wie im Demo-Script)
                            # Konvertiere zu Torch Tensor (CPU)
                            pts_tensor = torch.from_numpy(pts_centered)
                            
                            # Filterung anwenden (entfernt Rauschen, das das Modell verwirrt)
                            # pc_filtered ist der Tensor mit den sauberen Punkten
                            pc_filtered, _ = point_cloud_outlier_removal(pts_tensor)
                            
                            # Zurück zu Numpy für den Check, ob noch Punkte da sind
                            pc_filtered_np = pc_filtered.numpy()
                            
                            if len(pc_filtered_np) > 20:
                                # 4. INFERENCE STARTEN
                                # Wir übergeben die GEFILTERTEN und ZENTRIERTEN Punkte
                                grasps_found, scores_found = GraspGenSampler.run_inference(
                                    pc_filtered_np,
                                    grasp_sampler,
                                    grasp_threshold=GRASP_THRESHOLD, 
                                    num_grasps=200,      # Intern viele generieren
                                    topk_num_grasps=10   # Nur die Top 10 anzeigen
                                )
                                
                                # 5. ERGEBNISSE VERARBEITEN & RÜCKTRANSFORMIEREN
                                if len(grasps_found) > 0:
                                    if isinstance(grasps_found, torch.Tensor):
                                        grasps_found = grasps_found.cpu().numpy()
                                    
                                    # Homogene Koordinaten fixen
                                    grasps_found[:, 3, 3] = 1
                                    
                                    # Transformations-Matrix für die Rückverschiebung erstellen
                                    # Wir müssen die Grasps vom Ursprung (0,0,0) wieder zur echten Position (centroid) schieben
                                    T_back = tra.translation_matrix(centroid)
                                    
                                    grasps_world_frame = []
                                    for g_centered in grasps_found:
                                        # Matrix Multiplikation: Verschiebung * Grasp_im_Ursprung
                                        g_world = T_back @ g_centered
                                        grasps_world_frame.append(g_world)
                                    
                                    # 6. VISUALISIEREN
                                    grasp_vis_geometry = grasps_to_o3d_lineset(
                                        grasps_world_frame, 
                                        gripper_width=0.08, 
                                        color=[0, 1, 0]
                                    )
                                    
                                    if grasp_vis_geometry is not None:
                                        vis.add_geometry(grasp_vis_geometry, False)
                                        previous_geometries.append(grasp_vis_geometry)
                                        
                        except Exception as e:
                            print(f"Grasp Inference Error: {e}")

            contour_color = (0, 0, 255) if is_targeted else (0, 255, 0)
            cv2.drawContours(color_image, [obj['contour']], -1, contour_color, 2)
            
            # Label 1: Name & Distanz
            label_text = f"{obj['name']} ({obj['dist_m']:.2f}m)"
            cv2.putText(color_image, label_text, tuple(obj['contour'][0]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, contour_color, 2)
            
            cx, cy, cw, ch = cv2.boundingRect(obj['contour'])
            bbox_da3 = [cx, cy, cx+cw, cy+ch]
            
            # Rufe deine Funktion auf
            da3_thickness_m = estimate_depth(da3_map_meters, bbox_da3)
            da3_thickness_cm = da3_thickness_m * 100.0
            # Anzeige erstellen
            da3_label = f"Depth: {da3_thickness_cm:.2f}"
            
            # Text unter dem existierenden Text anzeigen
            text_pos_da3 = (obj['contour'][0][0], obj['contour'][0][1] + 40)
            cv2.putText(color_image, da3_label, text_pos_da3, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

            # Label 2: Maße (PCA)
            #label_dims = f"{length_cm:.1f}x{width_cm:.1f} cm"
            #text_pos_y = obj['contour'][0][1] + 20 
            #cv2.putText(color_image, label_dims, (obj['contour'][0][0], text_pos_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            if is_targeted:
                cv2.putText(color_image, f"TARGET: {obj['name']}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                
                # Zeile 2: LÄNGE, HÖHE (aus PCA) und DICKE (aus DA3)
                # Formattierung: L=Länge, H=Höhe, T=DA3-Dicke
                stats_text = f"L: {length_cm:.1f}cm | H: {height_cm:.1f}cm | DA3-T: {da3_thickness_cm:.2f}"
                
                cv2.putText(color_image, stats_text, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        if targeted_object_info_for_frame:
             info = targeted_object_info_for_frame

        vis.poll_events()
        vis.update_renderer()
        cv2.imshow("223 Gesture Control", color_image)
        
        if cv2.waitKey(1) & 0xFF == ord('q'): break

finally:
    pipeline.stop()
    vis.destroy_window()
    cv2.destroyAllWindows()