import cv2

capture = cv2.VideoCapture(0)

if not capture.isOpened():
    print("Video is Not Opened")
    exit()

print("Camera is rollin")

while True:
    ret, frame = capture.read() 

    if not ret:
        print("Did not grab frame")
        break

    flippedFrame = cv2.flip(frame, 1)
    
    cv2.imshow("Video", flippedFrame)

    if cv2.waitKey(25) & 0xFF == ord('q'):
        print("Camera is closing")
        break

capture.release()
cv2.destroyAllWindows()

