import cv2
import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision.core.image import Image, ImageFormat
from mediapipe.tasks.python.vision import hand_landmarker
import os
import collections
import math
import time

# Landmark Constants
MIDDLE_MCP = 9
THUMB_TIP = 4
INDEX_TIP = 8

class GestureEngine:
    def __init__(self):
        self.history = collections.deque(maxlen=4)
        self.pinch_active = False

    def get_gesture(self, landmarks):
        tips = [8, 12, 16, 20]
        mcps = [5, 9, 13, 17]
        # Extension: Tip must be significantly above MCP
        ext = [landmarks[t].y < landmarks[m].y - 0.02 for t, m in zip(tips, mcps)]
        
        # Strict Fist Check
        palm = landmarks[MIDDLE_MCP]
        tip_dists = [math.hypot(landmarks[t].x - palm.x, landmarks[t].y - palm.y) for t in tips]
        is_fist = all(d < 0.11 for d in tip_dists) and abs(landmarks[THUMB_TIP].x - landmarks[5].x) < 0.06

        # Strict Pinch Check: Thumb and Index tips touching (dist ~ 0)
        # Other fingers (Middle, Ring, Pinky) must be extended
        t_tip, i_tip = landmarks[THUMB_TIP], landmarks[INDEX_TIP]
        d_pinch = math.hypot(t_tip.x - i_tip.x, t_tip.y - i_tip.y)
        
        # Threshold 0.03 represents physical contact in normalized space
        is_pinching = (d_pinch < 0.05 and ext[1] and ext[2] and ext[3])

        if is_pinching: return "pinch"
        if is_fist: return "fist"
        if ext[0] and not any(ext[1:]): return "1 finger"
        if ext[0] and ext[1] and not any(ext[2:]): return "2 finger"
        return "none"

def hand_tracker_generator(model_path='hand_landmarker.task'):
    cap = cv2.VideoCapture(0)
    engine = GestureEngine()

    # Container to share data between the callback and the generator loop
    latest_data = {
        "gesture": "none",
        "gx": None,
        "gy": None,
        "landmarks": None
    }

    # Callback function that MediaPipe calls when an async detection is finished
    def result_callback(result, output_image, timestamp_ms):
        if result.hand_landmarks:
            lms = result.hand_landmarks[0]
            latest_data["gesture"] = engine.get_gesture(lms)
            latest_data["gx"] = lms[5].x
            latest_data["gy"] = lms[5].y
            latest_data["landmarks"] = lms
        else:
            latest_data["gesture"] = "none"
            latest_data["gx"] = None
            latest_data["gy"] = None
            latest_data["landmarks"] = None

    options = hand_landmarker.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=hand_landmarker._RunningMode.LIVE_STREAM,
        num_hands=1,
        min_hand_detection_confidence=0.4,
        min_tracking_confidence=0.3,
        result_callback=result_callback
    )
    
    with hand_landmarker.HandLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            success, frame = cap.read()
            if not success: break
            
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            
            # Convert frame for MediaPipe
            mp_image = Image(image_format=ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            
            # Use current time in milliseconds as the timestamp
            timestamp_ms = int(time.time() * 1000)
            
            # Non-blocking async detection
            landmarker.detect_async(mp_image, timestamp_ms)

            # Draw the latest available results on the current frame
            gesture = latest_data["gesture"]
            gx, gy = latest_data["gx"], latest_data["gy"]
            lms = latest_data["landmarks"]

            if lms:
                for lm in lms:
                    cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 2, (0, 255, 0), -1)
                cv2.putText(frame, f"MODE: {gesture.upper()}", (20, 40), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            yield frame, gesture, gx, gy
            
    cap.release()