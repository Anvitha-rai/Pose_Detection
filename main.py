import cv2
import time
from pose_detector import PoseDetector
from posture_module import PostureModule
from fall_detection_module import FallDetectionModule
from game_module import GameModule
from yoga_module import YogaModule
from air_drawing_module import AirDrawingModule

# Initialize
cap = cv2.VideoCapture(0)
pose_detector = PoseDetector()
posture_module = PostureModule()
fall_module = FallDetectionModule()
game_module = GameModule()
yoga_module = YogaModule()
air_drawing_module = AirDrawingModule()

current_mode = 1
prev_time = 0

print("Controls:")
print("1: Posture Mode")
print("2: Yoga Mode")
print("3: Game Mode")
print("4: Fall Detection Mode")
print("5: Air Drawing Mode")
print("U: Upload Reference Image (Yoga Mode only)")
print("ESC: Quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # Air Drawing handles its own hand detection
    if current_mode == 5:
        frame = air_drawing_module.process(frame)
    else:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results, landmarks = pose_detector.detect(frame, rgb_frame)

        curr_time = time.time()
        delta_time = curr_time - prev_time
        prev_time = curr_time

        if current_mode == 1:
            frame = posture_module.process(frame, landmarks, delta_time)
        elif current_mode == 2:
            frame = yoga_module.process(frame, landmarks)
        elif current_mode == 3:
            frame = game_module.process(frame, landmarks)
        elif current_mode == 4:
            frame = fall_module.process(frame, landmarks, delta_time)

    # Show current mode label
    mode_names = {
        1: "POSTURE",
        2: "YOGA",
        3: "GAME",
        4: "FALL DETECT",
        5: "AIR DRAWING"
    }
    cv2.putText(frame, f"Mode: {mode_names[current_mode]}",
                (frame.shape[1] - 260, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 250, 0), 2)

    cv2.imshow("Pose Intelligence System", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('1'):
        current_mode = 1
    elif key == ord('2'):
        current_mode = 2
    elif key == ord('3'):
        current_mode = 3
    elif key == ord('4'):
        current_mode = 4
    elif key == ord('5'):
        current_mode = 5
        air_drawing_module.reset()
    elif key == ord('u'):
        if current_mode == 2:
            cv2.destroyAllWindows()
            yoga_module.upload_reference_image()
    elif key == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()