import cv2
import mediapipe as mp
import numpy as np


mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose


def calculate_pushup_state(y_value, high_threshold, low_threshold, current_state):
    if current_state == "up" and y_value > low_threshold:
        return "down", False
    elif current_state == "down" and y_value < high_threshold:
        return "up", True
    return current_state, False


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        pushup_count = 0
        state = "up"  # can be "up" or "down"

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Flip and convert color
            frame = cv2.flip(frame, 1)
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False

            # Process with MediaPipe
            results = pose.process(image)

            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS
                )

                landmarks = results.pose_landmarks.landmark

                # Use nose y-position as a simple proxy for body height
                nose = landmarks[mp_pose.PoseLandmark.NOSE]
                y = nose.y  # normalized 0-1

                # Thresholds for up/down (you may need to adjust experimentally)
                high_threshold = 0.45
                low_threshold = 0.60

                state, counted = calculate_pushup_state(y, high_threshold, low_threshold, state)
                if counted:
                    pushup_count += 1

                # Display current state and y-position for debugging
                cv2.putText(
                    image,
                    f"State: {state}  y: {y:.2f}",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

            # Draw push-up count
            cv2.putText(
                image,
                f"Push-ups: {pushup_count}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2,
            )

            cv2.imshow("Push-up Counter", image)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
