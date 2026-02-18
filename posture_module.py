import cv2
import math
from utils import get_xy, get_midpoint

class PostureModule:
    def __init__(self):
        # More relaxed thresholds for natural sitting
        self.vertical_tolerance = 25  # Allow 65-115 degrees (was 15)
        self.horizontal_tolerance = 30  # Allow more side-to-side movement (was 10)
        self.angle_history = []  # store last few angles for smoothing
        self.tilt_history = []   # store left/right tilt history
        self.history_length = 10  # Increased smoothing for stability (was 5)
        self.shoulder_tilt_threshold = 35  # More forgiving shoulder alignment (was 20)

    def process(self, frame, landmarks, delta_time):
        if not landmarks:
            return frame

        # Get landmarks: shoulders, nose, and hips for better posture detection
        left_shoulder = get_xy(landmarks, 11)
        right_shoulder = get_xy(landmarks, 12)
        nose = get_xy(landmarks, 0)
        left_hip = get_xy(landmarks, 23)
        right_hip = get_xy(landmarks, 24)

        if left_shoulder and right_shoulder and nose:
            # Extract only x, y coordinates (first 2 values)
            left_shoulder_xy = (int(left_shoulder[0]), int(left_shoulder[1]))
            right_shoulder_xy = (int(right_shoulder[0]), int(right_shoulder[1]))
            nose_xy = (int(nose[0]), int(nose[1]))
            
            # Shoulder midpoint
            shoulder_mid = get_midpoint(left_shoulder, right_shoulder)
            if not shoulder_mid:
                return frame
            
            shoulder_mid_xy = (int(shoulder_mid[0]), int(shoulder_mid[1]))

            # Calculate hip midpoint if available (better for full posture)
            if left_hip and right_hip:
                hip_mid = get_midpoint(left_hip, right_hip)
                # Use hip to shoulder vector for better spine representation
                base_point = hip_mid
            else:
                # Fallback to shoulder midpoint
                base_point = shoulder_mid

            # Spine vector: base_point -> nose
            dx = nose[0] - shoulder_mid[0]
            dy = shoulder_mid[1] - nose[1]  # invert y-axis for OpenCV

            if abs(dx) < 1 and abs(dy) < 1:
                return frame

            # --- Calculate forward/backward lean angle ---
            # Angle from vertical (90° = perfectly upright)
            spine_angle = math.degrees(math.atan2(abs(dy), abs(dx)))

            # --- Calculate left/right tilt ---
            # Horizontal deviation (0 = centered, positive = right lean, negative = left lean)
            horizontal_tilt = dx  # Raw pixel difference

            # --- Smooth angles over last frames ---
            self.angle_history.append(spine_angle)
            if len(self.angle_history) > self.history_length:
                self.angle_history.pop(0)
            avg_angle = sum(self.angle_history) / len(self.angle_history)

            self.tilt_history.append(horizontal_tilt)
            if len(self.tilt_history) > self.history_length:
                self.tilt_history.pop(0)
            avg_tilt = sum(self.tilt_history) / len(self.tilt_history)

            # --- Shoulder alignment check (for left/right lean) ---
            shoulder_diff_y = abs(left_shoulder[1] - right_shoulder[1])

            # --- Posture classification with relaxed thresholds ---
            is_vertical_good = (90 - self.vertical_tolerance) <= avg_angle <= (90 + self.vertical_tolerance)
            is_horizontal_good = abs(avg_tilt) < self.horizontal_tolerance
            is_shoulder_level = shoulder_diff_y < self.shoulder_tilt_threshold

            if is_vertical_good and is_horizontal_good and is_shoulder_level:
                messages = ["Good Posture "]
                color = (0, 255, 0)  # green
            else:
                messages = ["Bad Posture", "Sit Straight"]
                color = (0, 0, 255)  # red

            # Display messages line by line
            y_position = 80
            line_spacing = 40
            
            for message in messages:
                cv2.putText(frame, message, (20, y_position),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 3)
                y_position += line_spacing

            # Optional: Draw visual guides
            # Draw shoulder line (using only x,y coordinates)
            cv2.line(frame, left_shoulder_xy, right_shoulder_xy, (255, 255, 0), 2)
            # Draw spine line
            cv2.line(frame, shoulder_mid_xy, nose_xy, (0, 255, 255), 2)

        return frame