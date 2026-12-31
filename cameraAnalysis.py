from collections import deque
import os
import cv2
import joblib
import mediapipe as mp
import time
import numpy as np
import threading

COLLECT_MODE = False
MODEL_PATH = "gesture_model.joblib"
DATASET_PATH = "hand_gestures.npz"
CONF_THRESHOLD = 0.70
SMOOTH_WINDOW = 5

KEY_TO_LABEL = {
    ord("1"): "A&M",
    ord("2"): "UT",
    ord("3"): "UH",
    ord("4"): "Rice",
    ord("5"): "Special (A&M)",
    ord("6"): "None"
}

samples_X = []
samples_y = []

last_save_time = 0.0
save_cooldown_sec = 0.12

landmarks_lock = threading.Lock()
detected_hands = 0

capture = cv2.VideoCapture(0)

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

arrayOfHandMarksOne = np.zeros((21, 2))
arrayOfHandMarksTwo = np.zeros((21, 2))

clf = None
if not COLLECT_MODE:
    clf = joblib.load(MODEL_PATH)

history_hand1 = deque(maxlen=SMOOTH_WINDOW)
history_hand2 = deque(maxlen=SMOOTH_WINDOW)

def normalize_landmarks(landmarks_21x2: np.ndarray) -> np.ndarray:
    points = np.asarray(landmarks_21x2, dtype=np.float32)
    wrist = points[0]
    centered = points - wrist

    scale = float(np.linalg.norm(points[9] - wrist))
    if scale < 1e-6:
        scale = 1.0

    return (centered / scale).reshape(-1)

def on_result(result, output_image: mp.Image, timestamp_ms: int):
    global detected_hands

    numHands = len(result.hand_landmarks)
    #print(f"Detected {len(result.hand_landmarks)} hand(s) at {timestamp_ms} ms.")

    with landmarks_lock:
        detected_hands = numHands
        if len(result.hand_landmarks) == 0:
            arrayOfHandMarksOne.fill(0)
            arrayOfHandMarksTwo.fill(0)
        elif len(result.hand_landmarks) == 1:
            arrayOfHandMarksTwo.fill(0)
            for hand in result.hand_landmarks:
                for i in range(len(hand)):
                    arrayOfHandMarksOne[i][0] = hand[i].x
                    arrayOfHandMarksOne[i][1] = hand[i].y
            #print(arrayOfHandMarksOne)
        else:

            for i in range(len(result.hand_landmarks[0])):
                arrayOfHandMarksOne[i][0] = result.hand_landmarks[0][i].x
                arrayOfHandMarksOne[i][1] = result.hand_landmarks[0][i].y

            for i in range(len(result.hand_landmarks[1])):
                arrayOfHandMarksTwo[i][0] = result.hand_landmarks[1][i].x
                arrayOfHandMarksTwo[i][1] = result.hand_landmarks[1][i].y

            #print(arrayOfHandMarksOne)
            #print(arrayOfHandMarksTwo)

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

last_timestamp_ms = -1

with HandLandmarker.create_from_options(options) as landmarker:
    # Async: automatically drops incoming camera frames when busy so results stay current
    while True:
        with landmarks_lock:
            drawHands = detected_hands
            hand1_snapshot = arrayOfHandMarksOne.copy()
            hand2_snapshot = arrayOfHandMarksTwo.copy()

            hand_1_normalized = hand1_snapshot.copy()
            hand_2_normalized = hand2_snapshot.copy()

        ret, frame = capture.read() 

        if not ret:
            print("Did not grab frame")
            break

        flippedFrame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(flippedFrame, cv2.COLOR_BGR2RGB)

        padPixels = 20
        height, width = flippedFrame.shape[:2]     

        hand1_snapshot[:, 0] *= flippedFrame.shape[1]
        hand1_snapshot[:, 1] *= flippedFrame.shape[0]

        hand2_snapshot[:, 0] *= flippedFrame.shape[1]
        hand2_snapshot[:, 1] *= flippedFrame.shape[0]

        if drawHands == 1:
            history_hand2.clear()

            x_min1 = min(hand1_snapshot[:, 0])
            y_min1 = min(hand1_snapshot[:, 1])

            x_max1 = max(hand1_snapshot[:, 0])
            y_max1 = max(hand1_snapshot[:, 1])

            pad_x_min1 = int(max(0, x_min1 - padPixels))
            pad_y_min1 = int(max(0, y_min1 - padPixels))
            pad_x_max1 = int(min(width - 1, x_max1 + padPixels))
            pad_y_max1 = int(min(height - 1, y_max1 + padPixels))

            cv2.putText(flippedFrame, str(drawHands) + " Hand In Frame", (30, 40), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 0, 0), 2)

            cv2.rectangle(flippedFrame, (pad_x_min1, pad_y_min1), (pad_x_max1, pad_y_max1), (0, 255, 0), 2)

            if not COLLECT_MODE and clf is not None and np.linalg.norm(hand_1_normalized) > 1e-6:
                feat1 = normalize_landmarks(hand_1_normalized).reshape(1, -1)
                probs1 = clf.predict_proba(feat1)[0]
                idx1 = int(np.argmax(probs1))
                prob1 = float(probs1[idx1])
                raw1 = str(clf.classes_[idx1]) if prob1 >= CONF_THRESHOLD else "Unknown"
                history_hand1.append(raw1)
                pred1 = max(set(history_hand1), key=list(history_hand1).count)
                text1 = f"{pred1} ({prob1:.2f})" if raw1 != "Unknown" else "Unknown"
                cv2.putText(flippedFrame, text1, (pad_x_min1, max(25, pad_y_min1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

        elif drawHands == 2:
            x_min1 = min(hand1_snapshot[:, 0])
            y_min1 = min(hand1_snapshot[:, 1])
            
            x_max1 = max(hand1_snapshot[:, 0])
            y_max1 = max(hand1_snapshot[:, 1])

            pad_x_min1 = int(max(0, x_min1 - padPixels))
            pad_y_min1 = int(max(0, y_min1 - padPixels))
            pad_x_max1 = int(min(width - 1, x_max1 + padPixels))
            pad_y_max1 = int(min(height - 1, y_max1 + padPixels))
            
            

            x_min2 = min(hand2_snapshot[:, 0])
            y_min2 = min(hand2_snapshot[:, 1])
                        
            x_max2 = max(hand2_snapshot[:, 0])
            y_max2 = max(hand2_snapshot[:, 1])

            pad_x_min2 = int(max(0, x_min2 - padPixels))
            pad_y_min2 = int(max(0, y_min2 - padPixels))
            pad_x_max2 = int(min(width - 1, x_max2 + padPixels))
            pad_y_max2 = int(min(height - 1, y_max2 + padPixels))

            cv2.putText(flippedFrame, str(drawHands) + " Hands In Frame", (30, 40), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 0, 0), 2)


            cv2.rectangle(flippedFrame, (pad_x_min1, pad_y_min1), (pad_x_max1, pad_y_max1), (0, 255, 0), 2)
            
            cv2.rectangle(flippedFrame, (pad_x_min2, pad_y_min2), (pad_x_max2, pad_y_max2), (0, 0, 255), 2)

            if not COLLECT_MODE and clf is not None:
                if np.linalg.norm(hand_1_normalized) > 1e-6:
                    feat1 = normalize_landmarks(hand_1_normalized).reshape(1, -1)
                    probs1 = clf.predict_proba(feat1)[0]
                    idx1 = int(np.argmax(probs1))
                    prob1 = float(probs1[idx1])
                    raw1 = str(clf.classes_[idx1]) if prob1 >= CONF_THRESHOLD else "Unknown"
                    history_hand1.append(raw1)
                    pred1 = max(set(history_hand1), key=list(history_hand1).count)
                    text1 = f"{pred1} ({prob1:.2f})" if raw1 != "Unknown" else "Unknown"
                    cv2.putText(flippedFrame, text1, (pad_x_min1, max(25, pad_y_min1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
                if np.linalg.norm(hand_2_normalized) > 1e-6:
                    feat2 = normalize_landmarks(hand_2_normalized).reshape(1, -1)
                    probs2 = clf.predict_proba(feat2)[0]
                    idx2 = int(np.argmax(probs2))
                    prob2 = float(probs2[idx2])
                    raw2 = str(clf.classes_[idx2]) if prob2 >= CONF_THRESHOLD else "Unknown"
                    history_hand2.append(raw2)
                    pred2 = max(set(history_hand2), key=list(history_hand2).count)
                    text2 = f"{pred2} ({prob2:.2f})" if raw2 != "Unknown" else "Unknown"
                    cv2.putText(flippedFrame, text2, (pad_x_min2, max(25, pad_y_min2 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
        else: 
            history_hand1.clear()
            history_hand2.clear()
            cv2.putText(flippedFrame, "No Hands In Frame", (30, 40), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 0, 0), 2)

            

        mp_image = mp.Image(image_format= mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = time.monotonic_ns() // 1000000
        if timestamp_ms <= last_timestamp_ms:
            timestamp_ms = last_timestamp_ms + 1
        last_timestamp_ms = timestamp_ms

        landmarker.detect_async(mp_image, timestamp_ms)
        
        cv2.imshow("Video", flippedFrame)

        key = cv2.waitKey(25) & 0xFF

        now = time.monotonic()
        if COLLECT_MODE and key in KEY_TO_LABEL and (now - last_save_time) >= save_cooldown_sec:
            label = KEY_TO_LABEL[key]
            if drawHands >= 1:
                samples_X.append(normalize_landmarks(hand_1_normalized))
                samples_y.append(label)
                last_save_time = now
                print(f"Saved hand 1 as {label} (total: {len(samples_y)})")
            if drawHands == 2:
                samples_X.append(normalize_landmarks(hand_2_normalized))
                samples_y.append(label)
                print(f"Saved hand 2 as {label} (total: {len(samples_y)})")


        if key == ord("q"):
            print("Camera is closing")
            break

capture.release()
cv2.destroyAllWindows()

if COLLECT_MODE and len(samples_X) > 0:
    X_new = np.stack(samples_X, axis=0).astype(np.float32)
    y_new = np.asarray(samples_y)

    if os.path.exists(DATASET_PATH):
        with np.load(DATASET_PATH) as existing:
            X_old = existing["X"].astype(np.float32)
            y_old = existing["y"]

        if X_old.shape[1:] != X_new.shape[1:]:
            raise ValueError(
                f"Feature shape mismatch: existing {X_old.shape[1:]} vs new {X_new.shape[1:]}"
            )

        X_all = np.concatenate([X_old, X_new], axis=0)
        y_all = np.concatenate([y_old, y_new], axis=0)
    else:
        X_all = X_new
        y_all = y_new

    np.savez(DATASET_PATH, X=X_all, y=y_all)
    counts = dict(zip(*np.unique(y_all, return_counts=True)))
    print(
        f"Appended {len(y_new)} samples -> {DATASET_PATH} "
        f"(total: {len(y_all)}, shape: {X_all.shape})"
    )
    print(f"Label counts: {counts}")