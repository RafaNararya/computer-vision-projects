import cv2
import mediapipe as mp
import time
import numpy as np

capture = cv2.VideoCapture(0)

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

arrayOfHandMarksOne = np.zeros((21, 2))
arrayOfHandMarksTwo = np.zeros((21, 2))

def on_result(result, output_image: mp.Image, timestamp_ms: int):
    print(f"Detected {len(result.hand_landmarks)} hand(s) at {timestamp_ms} ms.")
    for hand in result.hand_landmarks:
        for i in range(len(hand)):
            arrayOfHandMarksOne[i][0] = hand[i].x
            arrayOfHandMarksOne[i][1] = hand[i].y
    print(arrayOfHandMarksOne)

    #print(f"Detected {result.hand_landmarks}")

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=VisionRunningMode.LIVE_STREAM,
    num_hands=2,
    result_callback=on_result,
)

if not capture.isOpened():
    print("Video is Not Opened")
    exit()

print("Camera is rollin")

with HandLandmarker.create_from_options(options) as landmarker:
    # Async: automatically drops incoming camera frames when busy so results stay current
    while True:
        ret, frame = capture.read() 

        if not ret:
            print("Did not grab frame")
            break

        flippedFrame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(flippedFrame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(image_format= mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = time.monotonic_ns() // 1000000
        landmarker.detect_async(mp_image, timestamp_ms)
        
        cv2.imshow("Video", flippedFrame)

        if cv2.waitKey(25) & 0xFF == ord('q'):
            print("Camera is closing")
            break

capture.release()
cv2.destroyAllWindows()

