import mediapipe as mp
import cv2


class PoseDetector:
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils

        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

    def detect(self, frame, rgb_frame):

        results = self.pose.process(rgb_frame)
        landmark_dict = None

        if results.pose_landmarks:

            # Draw landmarks
            self.mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS
            )

            landmark_dict = {}

            h, w, _ = frame.shape

            for idx, lm in enumerate(results.pose_landmarks.landmark):

                landmark_dict[idx] = (
                    int(lm.x * w),
                    int(lm.y * h),
                    lm.z,
                    lm.visibility
                )

        return frame, landmark_dict
