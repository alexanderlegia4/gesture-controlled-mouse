import mediapipe as mp
import numpy as np
import cv2, time, threading
from functions import *

annotated_frame = None

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# Define results callback
def on_result(result, output_image: mp.Image, timestamp_ms: int):
    # Annotate the landmarks on the frame
    global annotated_frame
    annotated_frame = draw_landmarks_on_image(output_image.numpy_view(), result)
    annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR)

    # Move mouse based on hand angle
    angle, magnitude = determine_hand_vector(result)
    t1 = threading.Thread(target=move_mouse_at_angle, kwargs={"angle": angle, "magnitude": magnitude*50})
    t1.start()

    # Check pinch for left click
    distance = check_pinch_distance(result, 4, 8)

    threshold = 0 if angle > 0 and angle < (np.pi) else 0.03
    if distance < threshold:
        pinch_start_ms = time.time()*1000
        print(time.time(), "LEFT CLICK")
        # t2 = threading.Thread(target=click_mouse)
        # t2.start()

    # Check pinch for right click
    # distance = check_pinch_distance(result, 4, 12)
    # if distance < 0.03:
        # t3 = threading.Thread(target=click_mouse, kwargs={"button": "right"})
        # t3.start()

# Configure hand landmarker
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="./dependencies/hand_landmarker.task"),
    running_mode=VisionRunningMode.LIVE_STREAM,
    num_hands=2,
    result_callback=on_result,
)

with HandLandmarker.create_from_options(options) as landmarker:
    cam = cv2.VideoCapture(0)
    start_time = time.time()

    window_name = "Gesture-Controlled Mouse"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    cv2.resizeWindow(window_name, 800, 800)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)

    while cam.isOpened():
        ok, frame = cam.read()

        if not ok or frame is None:
            continue

        frame = cv2.flip(frame, 1)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        timestamp_ms = int((time.time() - start_time)*1000)
        
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        landmarker.detect_async(mp_image, timestamp_ms)

        if annotated_frame is not None:
            cv2.imshow(window_name, annotated_frame)
        else:
            cv2.imshow(window_name, frame)

        if cv2.waitKey(1) & 0xFF==ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()

