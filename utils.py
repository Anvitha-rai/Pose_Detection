import math

# ------------------------------
# Safe function to get landmark coordinates
# Returns None if landmarks missing
# ------------------------------
def get_xy(landmarks, idx):
    if not landmarks:
        return None
    return landmarks.get(idx)


# ------------------------------
# Midpoint between two points
# Returns None if any point is None
# ------------------------------
def get_midpoint(p1, p2):
    if not p1 or not p2:
        return None
    x = (p1[0] + p2[0]) // 2
    y = (p1[1] + p2[1]) // 2
    return (x, y)


# ------------------------------
# Angle between three points (in degrees)
# Returns 0 if any point is None
# ------------------------------
def calculate_angle(a, b, c):
    if not a or not b or not c:
        return 0
    try:
        ab = (a[0] - b[0], a[1] - b[1])
        cb = (c[0] - b[0], c[1] - b[1])
        dot = ab[0]*cb[0] + ab[1]*cb[1]
        mag_ab = math.sqrt(ab[0]**2 + ab[1]**2)
        mag_cb = math.sqrt(cb[0]**2 + cb[1]**2)
        if mag_ab * mag_cb == 0:
            return 0
        angle = math.acos(dot / (mag_ab * mag_cb))
        return math.degrees(angle)
    except:
        return 0


# ------------------------------
# Distance between two points
# Returns 0 if any point is None
# ------------------------------
def calculate_distance(p1, p2):
    if not p1 or not p2:
        return 0
    return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)


# ------------------------------
# Vertical velocity
# Returns 0 if positions are None or delta_time is 0
# ------------------------------
def calculate_vertical_velocity(current_y, previous_y, delta_time):
    if current_y is None or previous_y is None or delta_time == 0:
        return 0
    return abs(current_y - previous_y) / delta_time


# ------------------------------
# Horizontal offset (X-axis)
# Returns 0 if any point is None
# ------------------------------
def calculate_horizontal_offset(p1, p2):
    if not p1 or not p2:
        return 0
    return p1[0] - p2[0]


# ------------------------------
# Pose similarity between reference and user angles
# Returns 0 if lists are empty
# ------------------------------
def calculate_similarity(ref_angles, user_angles):
    if not ref_angles or not user_angles or len(ref_angles) != len(user_angles):
        return 0
    total_diff = 0
    n = len(ref_angles)
    for r, u in zip(ref_angles, user_angles):
        total_diff += abs(r - u)
    # similarity score out of 100
    score = max(0, 100 - int(total_diff / n))
    return score