import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pyautogui, cv2, time

mp_hands = mp.tasks.vision.HandLandmarksConnections
mp_drawing = mp.tasks.vision.drawing_utils
mp_drawing_styles = mp.tasks.vision.drawing_styles

MARGIN = 10  # pixels
FONT_SIZE = 1
FONT_THICKNESS = 1
HANDEDNESS_TEXT_COLOR = (88, 205, 54) # vibrant green

def draw_landmarks_on_image(rgb_image, detection_result):
    hand_landmarks_list = detection_result.hand_landmarks
    handedness_list = detection_result.handedness
    annotated_image = np.copy(rgb_image)

    # Loop through the detected hands to visualize.
    for idx in range(len(hand_landmarks_list)):
        hand_landmarks = hand_landmarks_list[idx]
        handedness = handedness_list[idx]

        # Draw the hand landmarks.
        mp_drawing.draw_landmarks(
            annotated_image,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS,
            mp_drawing_styles.get_default_hand_landmarks_style(),
            mp_drawing_styles.get_default_hand_connections_style())

        # Get the top left corner of the detected hand's bounding box.
        height, width, _ = annotated_image.shape
        x_coordinates = [landmark.x for landmark in hand_landmarks]
        y_coordinates = [landmark.y for landmark in hand_landmarks]
        text_x = int(min(x_coordinates) * width)
        text_y = int(min(y_coordinates) * height) - MARGIN

        # Draw handedness (left or right hand) on the image.
        hand = {
            0: "left",
            1: "right"
        }

        cv2.putText(annotated_image, f"{hand[handedness[0].index]}",
                    (text_x, text_y), cv2.FONT_HERSHEY_DUPLEX,
                    FONT_SIZE, HANDEDNESS_TEXT_COLOR, FONT_THICKNESS, cv2.LINE_AA)

    return annotated_image


pyautogui.PAUSE = 0.0
def move_mouse_at_angle(angle: int, magnitude: int) -> None:
    # Determine x and y components required by resolving given vector
    move_x, move_y = magnitude*np.cos(angle), magnitude*np.sin(angle)
    pyautogui.move(move_x, move_y)

def determine_hand_vector(result) -> tuple[float, float]:
    # If no hands are detected
    if len(result.hand_landmarks) == 0:
        return 0, 0

    # Only proceed if it is the RIGHT hand is shown
    hand_index = 0
    for i in range(len(result.handedness)):
        if result.handedness[i][0].index == 1:
            hand_index = i

    # Get key landmarks for RIGHT hand
    wrist_x, wrist_y = result.hand_landmarks[hand_index][0].x, result.hand_landmarks[hand_index][0].y
    index_finger_mcp_x, index_finger_mcp_y = result.hand_landmarks[hand_index][5].x, result.hand_landmarks[hand_index][5].y

    # Create a vector from the wrist to the index finger mcp (lowest joint)
    v05 = np.array([index_finger_mcp_x - wrist_x, index_finger_mcp_y - wrist_y])
    angle = np.arctan2(v05[1], v05[0])
    magnitude = np.linalg.norm(v05)

    return angle, magnitude

def check_pinch_distance(result, landmarkid1, landmarkid2) -> float:
    # If no hands are detected
    if len(result.hand_landmarks) == 0:
        return 999

    # Only proceed if it is the RIGHT hand is shown
    hand_index = 0
    for i in range(len(result.handedness)):
        if result.handedness[i][0].index == 1:
            hand_index = i

    # Get key landmarks for RIGHT hand
    x1, y1, z1 = result.hand_world_landmarks[hand_index][landmarkid1].x, result.hand_world_landmarks[hand_index][landmarkid1].y, result.hand_world_landmarks[hand_index][landmarkid1].z
    x2, y2, z2 = result.hand_world_landmarks[hand_index][landmarkid2].x, result.hand_world_landmarks[hand_index][landmarkid2].y, result.hand_world_landmarks[hand_index][landmarkid2].z

    v1 = np.array([x1, y1, z1])
    v2 = np.array([x2, y2, z2])
    
    # Calculate Euclidean distance
    distance = np.linalg.norm(v1 - v2)

    return distance

def check_overlap(result, v1_points: tuple[int, int], v2_points:tuple[int, int]) -> bool:
    # If no hands are detected
    if len(result.hand_landmarks) == 0:
        return False

    # Only proceed if it is the RIGHT hand is shown
    hand_index = 0
    for i in range(len(result.handedness)):
        if result.handedness[i][0].index == 1:
            hand_index = i

    v1_point1 = np.array([result.hand_landmarks[hand_index][v1_points[0]].x, result.hand_landmarks[hand_index][v1_points[0]].y])
    v1_point2 = np.array([result.hand_landmarks[hand_index][v1_points[1]].x, result.hand_landmarks[hand_index][v1_points[1]].y])

    v2_point1 = np.array([result.hand_landmarks[hand_index][v2_points[0]].x, result.hand_landmarks[hand_index][v2_points[0]].y])
    v2_point2 = np.array([result.hand_landmarks[hand_index][v2_points[1]].x, result.hand_landmarks[hand_index][v2_points[1]].y])

    points = [v1_point1, v1_point2, v2_point1, v2_point2]
    points = np.asarray(points)
    x = points[:, 0]
    y = points[:, 1]
    # print(0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))
    
    return False

last_click_time = 0
def click_mouse(button="left"):
    global last_click_time

    current_time = time.time()

    if current_time - last_click_time > 1:
        last_click_time = time.time()
        pyautogui.click(button=button)