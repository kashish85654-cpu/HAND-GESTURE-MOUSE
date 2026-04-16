import cv2
import mediapipe as mp
import pyautogui
import math

cap = cv2.VideoCapture(0)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
draw = mp.solutions.drawing_utils

screen_w, screen_h = pyautogui.size()

clicked = False

while True:
    success, frame = cap.read()
    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:
            draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

            h, w, c = frame.shape

            lm_list = []
            for id, lm in enumerate(handLms.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append((id, cx, cy))

            if len(lm_list) != 0:

                # INDEX FINGER (cursor)
                x, y = lm_list[8][1], lm_list[8][2]
                screen_x = int(x * screen_w / w)
                screen_y = int(y * screen_h / h)
                pyautogui.moveTo(screen_x, screen_y)

                # THUMB + INDEX (click)
                x1, y1 = lm_list[8][1], lm_list[8][2]
                x2, y2 = lm_list[4][1], lm_list[4][2]

                distance = math.hypot(x2 - x1, y2 - y1)

                if distance < 40:
                    if not clicked:
                        pyautogui.click()
                        clicked = True
                else:
                    clicked = False

    cv2.imshow("Hand Gesture Virtual Mouse", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()