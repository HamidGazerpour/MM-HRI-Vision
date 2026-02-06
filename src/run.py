# ==============================================================================
# 3D OBJECT INTERACTION (YOLO11 + OBB + MEDIAPIPE + PCA MEASUREMENT)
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
import torch
from depth_anything_3.api import DepthAnything3
import trimesh.transformations as tra
#from GraspGen.grasp_gen.grasp_server import GraspGenSampler, load_grasp_cfg
from grasp_gen.grasp_server import GraspGenSampler, load_grasp_cfg


# ==============================================================================
# --- 1. CONFIGURATION PARAMETERS ---
# ==============================================================================

YOLO_MODEL_PATH = "yolo11m-seg.pt" 
YOLO_CONF_THRESHOLD = 0.45

# --- MediaPipe ---
MP_MODEL_PATH = 'hand_landmarker.task' 
HAND_NUM = 1
HAND_MIN_CONF = 0.5

# --- FILTER CLASSES ---
TARGET_CLASSES = [
    "cup", "bottle", "wine glass", "bowl", "spoon", "knife", "fork", 
    "cell phone", "remote", "keyboard", "mouse", "laptop",           
    "book", "scissors", "teddy bear", "toothbrush", "clock", "vase", 
    "backpack", "handbag", "suitcase", "orange", "apple", "banana", "tv"
]

# --- Camera ---
REALSENSE_WIDTH = 640
REALSENSE_HEIGHT = 480
REALSENSE_FPS = 30

# --- Interaction ---
POINTING_CONE_ANGLE_DEG = 20.0  
TARGET_STICKINESS_FACTOR = 0.8

# --- 3D processing ---
MIN_POINTS_FOR_OBJECT_PCD = 40
VOXEL_DOWN_SAMPLE_SIZE = 0.005 # Verfeinert für PCA (war 0.010)
STATISTICAL_OUTLIER_STD_RATIO = 0.5 # Etwas strenger (war 1.2)
STATISTICAL_OUTLIER_NB_NEIGHBORS = 40
MIN_OBJ_DEPTH_CLIP_M = 0.10
FALLBACK_MAX_OBJ_DEPTH_M = 2.5

# --- MEASUREMENT CONFIG (NEW) ---
PERCENTILE_CUT = 5.0  # Perzentil für PCA-Messung

# --- Visualization ---
SHOW_POINTING_RAY = True
POINTING_RAY_LENGTH = 2.0
POINTING_RAY_COLOR = [1, 0, 0] # Rot
RAY_SMOOTHING_FACTOR = 0.7
RAY_TIMEOUT_FRAMES = 1

# --- GraspGen ---
GRASP_CONFIG_PATH = "src/GraspGenModels/checkpoints/graspgen_robotiq_2f_140.yml"
GRASP_UPDATE_RATE = 5  # Nur alle 15 Frames berechnen
GRASP_TOP_K = 3         # Wir wollen nur den besten Grasp

# ==============================================================================
# --- 2. HELPER FUNCTIONS ---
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
    Computes dimensions via PCA and percentiles (V23 logic).
    """
    pts = np.asarray(pcd.points)
    if len(pts) < 10: return 0, 0, 0, None, None

    # 1. Center points
    mean = np.mean(pts, axis=0)
    centered_pts = pts - mean

    # 2. PCA (find principal axes)
    cov = np.cov(centered_pts.T)
    eigenvalues, eigenvectors = np.linalg.eig(cov)

    # 3. Rotate into PCA frame
    aligned_pts = np.dot(centered_pts, eigenvectors)

    # 4. Measure dimensions (remove outliers)
    lower = np.percentile(aligned_pts, percentile_cut, axis=0)
    upper = np.percentile(aligned_pts, 100 - percentile_cut, axis=0)
    
    dims = upper - lower # [dim_x, dim_y, dim_z]
    
    # Sort: longest edge first
    sorted_dims = sorted(dims, reverse=True)
    
    # Return: L, W, H in cm
    return sorted_dims[0]*100, sorted_dims[1]*100, sorted_dims[2]*100, eigenvectors, mean

def estimate_depth(da3_depth_map, bbox):
    """
    Estimates object "thickness"/depth from the DA3 map.
    
    Args:
        da3_depth_map (numpy.ndarray): Full DA3 depth map.
        bbox (list): [x1, y1, x2, y2] bounding-box coords.
        
    Returns:
        float: Estimated thickness/structure (relative value).
    """
    x1, y1, x2, y2 = map(int, bbox)
    h, w = da3_depth_map.shape
    
    # Safety check: clamp to image bounds
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    
    if x2 <= x1 or y2 <= y1:
        return 0.0

    # Crop region
    roi = da3_depth_map[y1:y2, x1:x2]
    
    # Compute relative "thickness"
    # Assumption: thickness = depth variation within the object region
    # 95th percentile (farthest) - 5th percentile (nearest)
    try:
        val_high = np.percentile(roi, 95)
        val_low = np.percentile(roi, 5)
        thickness_score = val_high - val_low
    except IndexError:
        return 0.0
        
    return thickness_score

def create_grasp_geometry(grasp_pose_matrix, color=[0, 1, 0], scale=0.1):
    """
    Creates an Open3D LineSet that visualizes a gripper from a pose.
    grasp_pose_matrix: 4x4 transform matrix
    """
    # Create a coordinate frame for orientation (Red=X, Green=Y, Blue=Z)
    mesh_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=scale, origin=[0, 0, 0])
    mesh_frame.transform(grasp_pose_matrix)
    
    # Optional: draw a "U" to approximate gripper jaws
    # Assumption: Y is between fingers, Z is approach vector (per gripper config)
    # Here we only draw approach vector and width
    points = [
        [0, -scale/2, 0], [0, scale/2, 0],      # Basisbreite
        [0, -scale/2, scale], [0, scale/2, scale] # Finger
    ]
    # Manually transform points with the matrix
    pts_homog = np.hstack((np.array(points), np.ones((4, 1))))
    pts_trans = (grasp_pose_matrix @ pts_homog.T).T[:, :3]
    
    lines = [[0, 1], [0, 2], [1, 3]]
    line_set = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(pts_trans),
        lines=o3d.utility.Vector2iVector(lines),
    )
    line_set.paint_uniform_color(color)
    
    return [mesh_frame, line_set]

# ==============================================================================
# --- 3. INITIALIZATION ---
# ==============================================================================
print("--- Start: V24 ---")
model = YOLO(YOLO_MODEL_PATH, task='segment') 

print(f"Loading MediaPipe model: {MP_MODEL_PATH}")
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

# --- REALSENSE FILTER SETUP (NEW) ---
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
print("--- Loading Depth Anything 3 ---")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Load model (da3base)
da3_model = DepthAnything3.from_pretrained("depth-anything/da3metric-large")
da3_model = da3_model.to(device=DEVICE)
# Warmup (optional, avoids first-frame lag)
print("DA3 model loaded and ready.")
print("--- Main loop started ---")

print("--- Loading GraspGen ---")
try:
    grasp_cfg = load_grasp_cfg(GRASP_CONFIG_PATH)
    grasp_sampler = GraspGenSampler(grasp_cfg)
    print("GraspGen erfolgreich geladen.")
except Exception as e:
    print(f"Warnung: GraspGen konnte nicht geladen werden: {e}")
    grasp_sampler = None

# Variables for grasp caching
current_frame_count = 0
cached_best_grasp_geometry = [] # Liste für Open3D Geometrien des Grasps
last_grasp_target_id = -1

# ==============================================================================
# --- 4. MAIN LOOP ---
# ==============================================================================
try:
    while True:
        # --- 0. Cleanup ---
        for geom in previous_geometries:
            vis.remove_geometry(geom, False)
        previous_geometries.clear()
        
        targeted_object_info_for_frame = None
        current_ray_origin, current_pointing_direction = None, None

        # --- 1. Camera & filters ---
        frames = pipeline.wait_for_frames()
        aligned_frames = align.process(frames)
        
        color_frame = aligned_frames.get_color_frame()
        depth_frame_aligned = aligned_frames.get_depth_frame()
        
        if not color_frame or not depth_frame_aligned: continue

        # --- APPLY FILTERS (NEW) ---
        depth_frame_filtered = spatial.process(depth_frame_aligned)
        depth_frame_filtered = temporal.process(depth_frame_filtered)
        
        color_image = np.asanyarray(color_frame.get_data())
        # Use the filtered depth image
        depth_image_m = np.asanyarray(depth_frame_filtered.get_data()).astype(np.float32) * depth_scale

        # --- 2. YOLO11 prediction ---
        results = model.predict(source=color_image, conf=YOLO_CONF_THRESHOLD, verbose=False, retina_masks=True)
        #print(results[0].boxes)
        
        # --- 2.5. DA3 depth estimation ---
        da3_input = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
        with torch.no_grad():
            da3_prediction = da3_model.inference([da3_input])
        da3_raw = da3_prediction.depth[0]
        focal_length = (depth_intrinsics.fx + depth_intrinsics.fy) / 2
        da3_map_meters = da3_raw * focal_length / 300.0

        # --- 3. Hand tracking ---
        image_rgb = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        detection_result = detector.detect(mp_image)
        
        if detection_result.hand_landmarks:
            hand_landmarks = detection_result.hand_landmarks[0]
            idx_tip = hand_landmarks[8]
            idx_mcp = hand_landmarks[5]
            
            tx, ty = int(idx_tip.x * REALSENSE_WIDTH), int(idx_tip.y * REALSENSE_HEIGHT)
            mx, my = int(idx_mcp.x * REALSENSE_WIDTH), int(idx_mcp.y * REALSENSE_HEIGHT)
            
            # Draw landmarks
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

        # --- 4. Pointing ray ---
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

        # --- 5. Object processing ---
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
                
                # --- NEW: EROSION (remove edges) ---
                kernel = np.ones((3,3), np.uint8)
                eroded_mask = cv2.erode(full_mask, kernel, iterations=1)
                bool_mask = eroded_mask.astype(bool)

                masked_depths = depth_image_m[bool_mask]
                valid_depths = masked_depths[(masked_depths > MIN_OBJ_DEPTH_CLIP_M) & (masked_depths < FALLBACK_MAX_OBJ_DEPTH_M)]
                if len(valid_depths) < MIN_POINTS_FOR_OBJECT_PCD: continue

                median_d = np.median(valid_depths)
                # Clip around median +/- 0.1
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
                        
                            # Create a box aligned to camera axes
                            aabb = pcd.get_axis_aligned_bounding_box()
                            aabb_extent = aabb.get_extent() # Gibt [dx, dy, dz] zurück
                            
                            # Open3D coords after RealSense deprojection:
                            # x = horizontal (length)
                            # y = vertical (height) - Y often points down, but length is positive
                            # z = depth
                            
                            # Convert to cm (* 100)
                            len_cm = aabb_extent[0] * 100  # X-Achse = Horizontale Länge
                            height_cm = aabb_extent[1] * 100 # Y-Achse = Vertikale Höhe
                            
                            # Note: we ignore width from pointcloud depth
                            # because "thickness" comes from the DA3 model.
                            
                            # Keep OBB only for nicer visualization
                            obb = pcd.get_oriented_bounding_box() 
                            center = obb.get_center()
                            
                            pts_np = np.asarray(pcd.points)
                            min_dist_m = np.min(pts_np[:, 2]) 
                            
                            object_details.append({
                                'pcd': pcd, 'obb': obb, 'center': center, 
                                'name': obj_name, 'id': i, 'contour': contour, 
                                'conf': float(box.conf[0]), 
                                'dist_m': min_dist_m,
                                'len_cm': len_cm,      # Horizontal
                                'h_cm': height_cm,     # Vertikal
                            })
                        except Exception as e: 
                            print(f"Fehler bei Dimensionen: {e}")
                            pass

        # --- 6. Selection ---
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

        # --- GraspGen ---
        current_frame_count += 1
        
        # Logic: update when a NEW object is targeted OR timer fires
        should_update_grasp = (target_id != -1) and (
            (current_frame_count % GRASP_UPDATE_RATE == 0) or (target_id != last_grasp_target_id)
        )

        # If no object is targeted, clear the cached grasp
        if target_id == -1:
            cached_best_grasp_geometry = []
            last_grasp_target_id = -1

        # --- GRASPGEN INFERENCE ---
        if should_update_grasp and grasp_sampler is not None:
            # Find the dictionary for the targeted object
            target_obj = next((item for item in object_details if item["id"] == target_id), None)
            
            if target_obj:
                # 1. Extract point cloud (Nx3 numpy array)
                pcd_obj = target_obj['pcd']
                pts = np.asarray(pcd_obj.points)
                
                # Continue only if enough points
                if len(pts) > 50:
                    try:
                        # 2. Center (IMPORTANT: GraspGen expects centered PC)
                        # See demo_object_pc.py logic
                        center = np.mean(pts, axis=0)
                        pts_centered = pts - center
                        
                        # Convert to float32 for Torch/GraspGen
                        # (Optionally remove outliers again if needed)
                        
                        # 3. Inference
                        # Pass centered PC. Threshold 0.05 is conservative.
                        grasps, scores = GraspGenSampler.run_inference(
                            pts_centered, 
                            grasp_sampler, 
                            grasp_threshold=0.5, # Filtere schlechte Grasps
                            num_grasps=20,       # Nicht zu viele generieren für Speed
                            topk_num_grasps=1    # Wir wollen nur den Besten
                        )

                        if len(grasps) > 0:
                            # 4. Take best grasp (index 0; run_inference sorts)
                            best_grasp_local = grasps[0].cpu().numpy() # 4x4 Matrix
                            best_grasp_local[3, 3] = 1.0 # Sicherstellen homogener Koordinaten

                            # 5. Transform back to world coordinates
                            # Grasp is relative to (0,0,0); object is at 'center'
                            T_translation = tra.translation_matrix(center)
                            best_grasp_world = T_translation @ best_grasp_local
                            
                            # 6. Create geometry and cache
                            cached_best_grasp_geometry = create_grasp_geometry(best_grasp_world, color=[0, 1, 0])
                            last_grasp_target_id = target_id
                            
                            print(f"Grasp gefunden! Score: {scores[0]:.2f}")
                        else:
                            print("Kein valider Grasp gefunden.")
                            cached_best_grasp_geometry = []
                            
                    except Exception as e:
                        print(f"GraspGen Fehler: {e}")
                        cached_best_grasp_geometry = []

        # --- GRASP VISUALIZATION ---
        # This runs EVERY frame (but uses cached geometry)
        if cached_best_grasp_geometry:
            for geom in cached_best_grasp_geometry:
                vis.add_geometry(geom, False)
                previous_geometries.append(geom) # Cleanup next loop (step 0)

        # --- 7. Visualization ---
        for obj in object_details:
            is_targeted = (obj['id'] == target_id)
            
            # Use PCA measurement values
            length_cm = obj['len_cm']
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

            contour_color = (0, 0, 255) if is_targeted else (0, 255, 0)
            cv2.drawContours(color_image, [obj['contour']], -1, contour_color, 2)
            
            # Label 1: Name & 3D position (camera coordinates)
            cx, cy, cz = obj['center']
            label_text = f"{obj['name']} (x:{cx:.2f}, y:{cy:.2f}, z:{cz:.2f}m)"
            cv2.putText(color_image, label_text, tuple(obj['contour'][0]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, contour_color, 2)
            
            cx, cy, cw, ch = cv2.boundingRect(obj['contour'])
            bbox_da3 = [cx, cy, cx+cw, cy+ch]
            
            # Rufe deine Funktion auf
            da3_thickness_m = estimate_depth(da3_map_meters, bbox_da3)
            da3_thickness_cm = da3_thickness_m * 100.0
            # Anzeige erstellen
            da3_label = f"Depth: {da3_thickness_cm:.2f}"
            
            # Show text below the existing label
            text_pos_da3 = (obj['contour'][0][0], obj['contour'][0][1] + 40)
            cv2.putText(color_image, da3_label, text_pos_da3, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

            # Label 2: Dimensions (PCA)
            #label_dims = f"{length_cm:.1f}x{width_cm:.1f} cm"
            #text_pos_y = obj['contour'][0][1] + 20 
            #cv2.putText(color_image, label_dims, (obj['contour'][0][0], text_pos_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            if is_targeted:
                cv2.putText(color_image, f"TARGET: {obj['name']}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                
                # Line 2: LENGTH, HEIGHT (from PCA) and THICKNESS (from DA3)
                # Format: L=length, H=height, T=DA3 thickness
                stats_text = f"L: {length_cm:.1f}cm | H: {height_cm:.1f}cm | DA3-T: {da3_thickness_cm:.2f}"
                
                cv2.putText(color_image, stats_text, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        if targeted_object_info_for_frame:
             info = targeted_object_info_for_frame

        vis.poll_events()
        vis.update_renderer()
        cv2.imshow("YOLO11 + MP Tasks (V24)", color_image)
        
        if cv2.waitKey(1) & 0xFF == ord('q'): break

finally:
    pipeline.stop()
    vis.destroy_window()
    cv2.destroyAllWindows()
