import cv2
import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision.core.image import Image, ImageFormat
from mediapipe.tasks.python.vision import hand_landmarker
import os

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)   # FASTER: Lower res
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

model_path = os.environ.get('MEDIAPIPE_HAND_MODEL', 'hand_landmarker.task')
if not os.path.exists(model_path):
    print(f"Error: model file '{model_path}' not found")
    print('Download from: https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker#models')
    raise FileNotFoundError(model_path)

# OPTIMIZED Options
base_options = BaseOptions(model_asset_path=model_path)
options = hand_landmarker.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.5,    # Skip weak hands
    min_tracking_confidence=0.4
)
landmarker = hand_landmarker.HandLandmarker.create_from_options(options)

try:
    frame_skip = 1  # Process every frame (adjust to 2 if still laggy)
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        # SKIP FRAMES for speed (reduces glitch when 2 hands)
        if frame_count % frame_skip != 0:
            cv2.imshow('Handtracker', frame)
            if cv2.waitKey(1) & 0xFF == 27: break
            continue
        
        # Process (unchanged)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = Image(image_format=ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(mp_image)
        
        # FIXED: hand_infos OUTSIDE loop
        hand_infos = []
        
        if result and result.hand_landmarks:
            h, w = frame.shape[:2]
            for idx, hand_landmarks in enumerate(result.hand_landmarks):
                hand_type = result.handedness[idx][0].category_name
                
                # Colors (unchanged)
                if hand_type == "Right":
                    point_color = (0, 0, 255)
                    line_color = (0, 0, 255)
                    label = "RIGHT"
                else:
                    point_color = (255, 0, 0)
                    line_color = (255, 0, 0)
                    label = "LEFT"
                
                # Dynamic points (your code)
                pts = []
                for lm in hand_landmarks:
                    x = int(lm.x * w)
                    y = int(lm.y * h)
                    pts.append((x, y))
                    cv2.circle(frame, (x, y), 5, point_color, -1)
                
                # Store wrist for text
                wrist_pos = pts[0]
                hand_infos.append({
                    'label': label, 'color': point_color,
                    'wrist_x': wrist_pos[0], 'wrist_y': wrist_pos[1]
                })
                
                # Connections (unchanged)
                try:
                    connections = hand_landmarker.HandLandmarksConnections.HAND_CONNECTIONS
                except:
                    connections = []
                for conn in connections:
                    start, end = conn.start, conn.end
                    if 0 <= start < len(pts) and 0 <= end < len(pts):
                        cv2.line(frame, pts[start], pts[end], line_color, 3)
        
        # FIXED: Flip ONCE, AFTER all drawing
        frame = cv2.flip(frame, 1)
        
        # FIXED: Text ONCE, AFTER flip
        flipped_w = frame.shape[1]
        for hand_info in hand_infos:
            mirrored_x = flipped_w - hand_info['wrist_x']
            mirrored_pos = (mirrored_x, hand_info['wrist_y'])
            cv2.putText(frame, hand_info['label'], mirrored_pos, 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, hand_info['color'], 3)
        
        cv2.imshow('Handtracker', frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
#optimize code
#recognize hand gesture
#define controls