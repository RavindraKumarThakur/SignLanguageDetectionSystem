import cv2
import mediapipe as mp
import numpy as np
import pickle
import tensorflow as tf

MODEL_PATH = "asl_landmark_model.h5"
LABEL_ENCODER_PATH = "label_encoder.pkl"

# Load model and encoder
model = tf.keras.models.load_model(MODEL_PATH)
with open(LABEL_ENCODER_PATH, "rb") as f:
    le = pickle.load(f)

# Setup MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# Open webcam
cap = cv2.VideoCapture(0)

print("[INFO] Starting webcam... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)

    if result.multi_hand_landmarks:
        hand = result.multi_hand_landmarks[0]

        # Draw landmarks
        mp_drawing.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        # Extract 42 landmark features
        features = []
        for lm in hand.landmark:
            features.extend([lm.x, lm.y])

        features = np.array(features).reshape(1, -1)

        # Predict
        probs = model.predict(features)[0]
        idx = np.argmax(probs)
        confidence = probs[idx]
        label = le.inverse_transform([idx])[0]

        # Display prediction
        cv2.putText(frame, f"{label}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,255,0), 3)
        cv2.putText(frame, f"{confidence*100:.1f}%", (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)
    else:
        cv2.putText(frame, "No Hand Detected", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    cv2.imshow("ASL Real-Time Detection", frame)

    # Quit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()
