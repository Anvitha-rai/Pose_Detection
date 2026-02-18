import cv2
from utils import get_xy, get_midpoint, calculate_horizontal_offset, calculate_vertical_velocity
import math

class FallDetectionModule:
    def __init__(self):
        self.previous_shoulder_mid = None
        self.baseline_shoulder_y = None
        self.baseline_head_x = None
        self.fall_cooldown = 0
        self.lean_threshold = 40  # Horizontal lean distance
        self.drop_threshold = 40  # Vertical drop distance
        
    def process(self, frame, landmarks, delta_time):
        if not landmarks:
            return frame
            
        # Get upper body points
        left_shoulder = get_xy(landmarks, 11)
        right_shoulder = get_xy(landmarks, 12)
        left_ear = get_xy(landmarks, 7)
        right_ear = get_xy(landmarks, 8)
        nose = get_xy(landmarks, 0)
        
        # Show fall alert if in cooldown
        if self.fall_cooldown > 0:
            self.fall_cooldown -= 1
            cv2.putText(frame, "FALL DETECTED!", (50, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
            cv2.putText(frame, "Emergency Alert!", (50, 100), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            return frame
        
        if not (left_shoulder and right_shoulder):
            return frame
            
        shoulder_mid = get_midpoint(left_shoulder, right_shoulder)
        
        # Get head position
        head_x = None
        if nose:
            head_x = nose[0]
        elif left_ear and right_ear:
            ear_mid = get_midpoint(left_ear, right_ear)
            head_x = ear_mid[0]
        
        # Initialize baseline positions (neutral/upright position)
        if self.baseline_shoulder_y is None:
            self.baseline_shoulder_y = shoulder_mid[1]
            
        if self.baseline_head_x is None and head_x:
            self.baseline_head_x = head_x
        
        # Update baseline if person moves up (more upright)
        if shoulder_mid[1] < self.baseline_shoulder_y - 10:
            self.baseline_shoulder_y = shoulder_mid[1]
            
        if head_x and abs(head_x - shoulder_mid[0]) < 20:
            self.baseline_head_x = head_x
        
        fall_detected = False
        fall_direction = ""
        
        # METHOD 1: Vertical drop (leaning forward/backward causes drop)
        vertical_drop = shoulder_mid[1] - self.baseline_shoulder_y
        
        cv2.putText(frame, f"Drop: {int(vertical_drop)} px", 
                   (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        if vertical_drop > self.drop_threshold:
            fall_detected = True
            fall_direction = "FORWARD/BACKWARD"
        
        # METHOD 2: Horizontal lean (left/right)
        if head_x and self.baseline_head_x:
            horizontal_lean = abs(head_x - self.baseline_head_x)
            
            cv2.putText(frame, f"Lean: {int(horizontal_lean)} px", 
                       (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            if horizontal_lean > self.lean_threshold:
                fall_detected = True
                if head_x > self.baseline_head_x:
                    fall_direction = "RIGHT"
                else:
                    fall_direction = "LEFT"
        
        # METHOD 3: Shoulder tilt angle
        if left_shoulder and right_shoulder:
            dx = right_shoulder[0] - left_shoulder[0]
            dy = right_shoulder[1] - left_shoulder[1]
            
            angle = abs(math.degrees(math.atan2(dy, dx)))
            if angle > 90:
                angle = 180 - angle
                
            cv2.putText(frame, f"Tilt: {int(angle)}°", 
                       (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Severe tilt = fall
            if angle > 30:
                fall_detected = True
                if not fall_direction:
                    fall_direction = "TILTED"
        
        # TRIGGER FALL ALERT
        if fall_detected:
            self.fall_cooldown = 60  # Show for 2 seconds
            
            # Print to console
            print("=" * 50)
            print(" FALL DETECTED")
            print(f"   Direction: {fall_direction}")
            print("=" * 50)
            
            # Display on screen
            cv2.putText(frame, "FALL DETECTED!", (50, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
            cv2.putText(frame, "Emergency Alert!", (50, 100), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        return frame
    
    def reset(self):
        """Reset detection state"""
        self.previous_shoulder_mid = None
        self.baseline_shoulder_y = None
        self.baseline_head_x = None
        self.fall_cooldown = 0