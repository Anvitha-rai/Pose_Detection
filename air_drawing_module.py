import cv2
import mediapipe as mp
import numpy as np


class AirDrawingModule:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        self.mp_draw = mp.solutions.drawing_utils

        self.canvas = None
        self.draw_color = (255, 0, 255)
        self.brush_thickness = 5
        self.xp, self.yp = 0, 0

        self.color_palette = [
            ((255, 0, 255), 50,  150, "PNK"),
            ((255, 0,   0), 200, 300, "BLU"),
            ((0, 255,   0), 350, 450, "GRN"),
            ((0, 0,   255), 500, 600, "RED"),
            ((0, 255, 255), 650, 750, "YLW"),
        ]
        self.eraser_color = (0, 0, 0)

    def _fingers_up(self, hand_landmarks, handedness_label):
        lm = hand_landmarks.landmark
        fingers = []

        if handedness_label == "Right":
            fingers.append(1 if lm[4].x < lm[3].x else 0)
        else:
            fingers.append(1 if lm[4].x > lm[3].x else 0)

        for tip_id in [8, 12, 16, 20]:
            fingers.append(1 if lm[tip_id].y < lm[tip_id - 2].y else 0)

        return fingers

    def _draw_palette(self, frame):
        for (color, x1, x2, label) in self.color_palette:
            cv2.rectangle(frame, (x1, 5), (x2, 95), color, -1)
            cv2.putText(frame, label, (x1 + 10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.rectangle(frame, (800, 5), (900, 95), (50, 50, 50), -1)
        cv2.putText(frame, "ERSR", (810, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        for (color, x1, x2, label) in self.color_palette:
            if color == self.draw_color:
                cv2.rectangle(frame, (x1, 5), (x2, 95), (255, 255, 255), 3)

    def process(self, frame):
        h, w, _ = frame.shape

        if self.canvas is None or self.canvas.shape[:2] != (h, w):
            self.canvas = np.zeros((h, w, 3), dtype=np.uint8)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        self._draw_palette(frame)

        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_lms, hand_info in zip(
                results.multi_hand_landmarks, results.multi_handedness
            ):
                self.mp_draw.draw_landmarks(
                    frame, hand_lms, self.mp_hands.HAND_CONNECTIONS
                )

                handedness_label = hand_info.classification[0].label
                fingers = self._fingers_up(hand_lms, handedness_label)

                x1 = int(hand_lms.landmark[8].x * w)
                y1 = int(hand_lms.landmark[8].y * h)

                # TWO FINGERS UP -> Select color
                if fingers[1] == 1 and fingers[2] == 1:
                    self.xp, self.yp = 0, 0
                    cv2.putText(frame, "SELECT MODE", (20, 140),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                    if y1 < 100:
                        for (color, px1, px2, _) in self.color_palette:
                            if px1 < x1 < px2:
                                self.draw_color = color
                        if 800 < x1 < 900:
                            self.draw_color = self.eraser_color

                # ONE FINGER UP -> Draw
                elif fingers[1] == 1 and fingers[2] == 0:
                    cv2.circle(frame, (x1, y1), self.brush_thickness,
                               self.draw_color, cv2.FILLED)
                    if self.xp == 0 and self.yp == 0:
                        self.xp, self.yp = x1, y1

                    thickness = self.brush_thickness
                    if self.draw_color == self.eraser_color:
                        thickness = max(self.brush_thickness * 4, 20)

                    cv2.line(self.canvas, (self.xp, self.yp), (x1, y1),
                             self.draw_color, thickness)
                    self.xp, self.yp = x1, y1

                    mode_label = "ERASER" if self.draw_color == self.eraser_color else "DRAWING"
                    cv2.putText(frame, mode_label, (20, 140),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                # 3 fingers -> Increase brush size
                elif sum(fingers[1:4]) == 3 and fingers[4] == 0:
                    self.xp, self.yp = 0, 0
                    self.brush_thickness = min(50, self.brush_thickness + 1)
                    cv2.putText(frame, "SIZE+", (20, 140),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)

                # 4 fingers -> Decrease brush size
                elif sum(fingers[1:5]) == 4:
                    self.xp, self.yp = 0, 0
                    self.brush_thickness = max(1, self.brush_thickness - 1)
                    cv2.putText(frame, "SIZE-", (20, 140),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)

                # FIST -> Clear canvas
                elif sum(fingers) == 0:
                    self.canvas = np.zeros((h, w, 3), dtype=np.uint8)
                    self.xp, self.yp = 0, 0
                    cv2.putText(frame, "CLEARED!", (20, 140),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

                else:
                    self.xp, self.yp = 0, 0

        else:
            self.xp, self.yp = 0, 0

        # Merge canvas onto frame
        canvas_gray = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        _, mask_inv = cv2.threshold(canvas_gray, 10, 255, cv2.THRESH_BINARY_INV)
        mask_inv = cv2.cvtColor(mask_inv, cv2.COLOR_GRAY2BGR)
        frame = cv2.bitwise_and(frame, mask_inv)
        frame = cv2.bitwise_or(frame, self.canvas)

        cv2.putText(frame, f"Brush: {self.brush_thickness}", (20, 180),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, "1=Draw  2=Select  Fist=Clear", (20, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        return frame

    def reset(self):
        self.canvas = None
        self.xp, self.yp = 0, 0