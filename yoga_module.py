import cv2
import mediapipe as mp
import tkinter as tk
from tkinter import filedialog
from utils import get_xy, calculate_angle, calculate_similarity

class YogaModule:
    def __init__(self):
        self.reference_angles = None
        self.reference_loaded = False
        self.mp_pose = mp.solutions.pose
        # Use static_image_mode=True with higher confidence for reference images
        self.pose = self.mp_pose.Pose(
            static_image_mode=True,
            model_complexity=2,
            min_detection_confidence=0.5
        )

    def upload_reference_image(self):
        root = tk.Tk()
        root.withdraw()
        file_path = filedialog.askopenfilename(
            title="Select Reference Yoga Image",
            filetypes=[("Image Files", "*.jpg *.png *.jpeg")]
        )
        if not file_path:
            print("No image selected")
            return

        image = cv2.imread(file_path)
        if image is None:
            print("Failed to load image")
            return

        print(f"Reference file selected: {file_path}")

        # Convert to RGB
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb)

        if results.pose_landmarks:
            # Convert landmarks to the same format as live detection
            landmarks = {}
            h, w, _ = image.shape
            for idx, lm in enumerate(results.pose_landmarks.landmark):
                # Store as (x, y, z, visibility) - same format as live feed
                landmarks[idx] = (int(lm.x * w), int(lm.y * h), lm.z, lm.visibility)
            
            print(f"Detected {len(landmarks)} landmarks")
            
            # Extract reference angles
            self.reference_angles = self.extract_angles(landmarks)
            
            if self.reference_angles and len(self.reference_angles) == 4:
                self.reference_loaded = True
                print("Reference pose loaded successfully.")
                print(f"Reference angles: {self.reference_angles}")
            else:
                print(f"Failed to extract angles. Got: {self.reference_angles}")
                self.reference_loaded = False
        else:
            print("No pose detected in the image. Try a clearer image with full body visible.")

    def extract_angles(self, landmarks):
        """Extract key joint angles from landmarks"""
        angles = []
        if not landmarks:
            return angles
        
        try:
            # Left arm angle (shoulder-elbow-wrist)
            left_arm = calculate_angle(
                get_xy(landmarks, 11),  # left shoulder
                get_xy(landmarks, 13),  # left elbow
                get_xy(landmarks, 15)   # left wrist
            )
            if left_arm is not None:
                angles.append(left_arm)
            
            # Right arm angle (shoulder-elbow-wrist)
            right_arm = calculate_angle(
                get_xy(landmarks, 12),  # right shoulder
                get_xy(landmarks, 14),  # right elbow
                get_xy(landmarks, 16)   # right wrist
            )
            if right_arm is not None:
                angles.append(right_arm)
            
            # Left leg angle (hip-knee-ankle)
            left_leg = calculate_angle(
                get_xy(landmarks, 23),  # left hip
                get_xy(landmarks, 25),  # left knee
                get_xy(landmarks, 27)   # left ankle
            )
            if left_leg is not None:
                angles.append(left_leg)
            
            # Right leg angle (hip-knee-ankle)
            right_leg = calculate_angle(
                get_xy(landmarks, 24),  # right hip
                get_xy(landmarks, 26),  # right knee
                get_xy(landmarks, 28)   # right ankle
            )
            if right_leg is not None:
                angles.append(right_leg)
            
        except Exception as e:
            print(f"Error extracting angles: {e}")
            return []
        
        return angles

    def process(self, frame, landmarks):
        if not landmarks:
            cv2.putText(frame, "No pose detected", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            return frame
            
        if not self.reference_loaded:
            cv2.putText(frame, "Press U to upload reference image", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            return frame

        # Extract current pose angles
        user_angles = self.extract_angles(landmarks)
        
        # Check if we have valid angles
        if not user_angles or len(user_angles) != 4:
            cv2.putText(frame, "Cannot detect full pose", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            return frame
        
        if not self.reference_angles or len(self.reference_angles) != 4:
            cv2.putText(frame, "Reference pose invalid - reload image", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            return frame

        # Calculate similarity
        similarity_score = calculate_similarity(self.reference_angles, user_angles)
        
        # Display with color coding
        if similarity_score >= 90:
            color = (0, 255, 0)  # Green - Excellent
            feedback = "Excellent"
        elif similarity_score >= 75:
            color = (0, 255, 255)  # Yellow - Good
            feedback = "Good! Keep it up"
        elif similarity_score >= 60:
            color = (0, 165, 255)  # Orange - Needs work
            feedback = "Getting there"
        else:
            color = (0, 0, 255)  # Red - Poor
            feedback = "Adjust your pose"

        # Display feedback
        cv2.putText(frame, f"Pose Accuracy: {similarity_score}%", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
        cv2.putText(frame, feedback, (20, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        return frame