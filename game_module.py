import cv2
from utils import get_xy, get_midpoint, calculate_horizontal_offset, calculate_distance


class GameModule:
    def __init__(self):

        # Character position
        self.character_x = 320
        self.character_y = 380

        self.jump_active = False
        self.jump_velocity = 0

        self.previous_right_wrist = None
        self.punch_threshold = 60

    def process(self, frame, landmarks):

        h, w, _ = frame.shape

        left_wrist = get_xy(landmarks, 15)
        right_wrist = get_xy(landmarks, 16)
        left_shoulder = get_xy(landmarks, 11)
        right_shoulder = get_xy(landmarks, 12)
        left_hip = get_xy(landmarks, 23)
        right_hip = get_xy(landmarks, 24)

        if left_wrist and right_wrist and left_shoulder and right_shoulder and left_hip and right_hip:

            # ----------------------------------
            # 1️⃣ Jump Detection (both hands up)
            # ----------------------------------
            if (left_wrist[1] < left_shoulder[1] and
                right_wrist[1] < right_shoulder[1]):

                if not self.jump_active:
                    self.jump_active = True
                    self.jump_velocity = -20

            # Jump physics
            if self.jump_active:
                self.character_y += self.jump_velocity
                self.jump_velocity += 2

                if self.character_y >= 380:
                    self.character_y = 380
                    self.jump_active = False

            # ----------------------------------
            # 2️⃣ Lean Detection (move left/right)
            # ----------------------------------
            shoulder_mid = get_midpoint(left_shoulder, right_shoulder)
            hip_mid = get_midpoint(left_hip, right_hip)

            offset = calculate_horizontal_offset(
                shoulder_mid, hip_mid
            )

            if offset > 20:
                self.character_x += 10
            elif offset < -20:
                self.character_x -= 10

            # Boundary control
            self.character_x = max(50, min(w - 50, self.character_x))

            # ----------------------------------
            # 3️⃣ Punch Detection (speed based)
            # ----------------------------------
            if self.previous_right_wrist is not None:

                distance = calculate_distance(
                    right_wrist,
                    self.previous_right_wrist
                )

                if distance > self.punch_threshold:
                    cv2.putText(frame, "ATTACK!",
                                (250, 100),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1.2, (0, 0, 255), 3)

            self.previous_right_wrist = right_wrist

        # ----------------------------------
        # Draw character
        # ----------------------------------
        cv2.rectangle(frame,
                      (self.character_x - 25, self.character_y - 50),
                      (self.character_x + 25, self.character_y),
                      (0, 255, 0), -1)

        return frame
