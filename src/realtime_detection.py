import cv2
import mediapipe as mp
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
import pickle
from collections import deque
import time
from tensorflow.keras.optimizers import AdamW


class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.rate = rate

        self.att = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=embed_dim)
        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="gelu"),
            layers.Dropout(rate),
            layers.Dense(embed_dim),
        ])
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(rate)
        self.dropout2 = layers.Dropout(rate)

    def call(self, inputs, training=False):
        attn_output = self.att(inputs, inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)

    def get_config(self):
        config = super().get_config()
        config.update({
            "embed_dim": self.embed_dim,
            "num_heads": self.num_heads,
            "ff_dim": self.ff_dim,
            "rate": self.rate,
        })
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)


class UltimateLandmarkExtractor:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.75,
            min_tracking_confidence=0.6
        )

        self.THUMB = [1, 2, 3, 4]
        self.INDEX = [5, 6, 7, 8]
        self.MIDDLE = [9, 10, 11, 12]
        self.RING = [13, 14, 15, 16]
        self.PINKY = [17, 18, 19, 20]
        self.FINGERS = [self.THUMB, self.INDEX,
                        self.MIDDLE, self.RING, self.PINKY]

    def detect_hand_orientation(self, landmarks):
        landmarks = np.array(landmarks).reshape(-1, 3)
        wrist = landmarks[0]
        index_mcp = landmarks[5]
        pinky_mcp = landmarks[17]
        v1 = index_mcp - wrist
        v2 = pinky_mcp - wrist
        cross = np.cross(v1[:2], v2[:2])
        return 'back' if cross < 0 else 'palm'

    def mirror_landmarks(self, landmarks):
        landmarks = np.array(landmarks).reshape(-1, 3)
        landmarks[:, 0] = 1 - landmarks[:, 0]
        return landmarks.flatten()

    def normalize_landmarks(self, landmarks):
        landmarks = np.array(landmarks).reshape(-1, 3)
        wrist = landmarks[0]
        landmarks = landmarks - wrist
        max_dist = np.max(np.linalg.norm(landmarks, axis=1))
        if max_dist > 0:
            landmarks = landmarks / max_dist
        return landmarks

    def compute_distances(self, landmarks):
        features = []
        key_points_idx = [0, 4, 8, 12, 16, 20, 5, 9, 13, 17]
        key_points = landmarks[key_points_idx]
        for i in range(len(key_points)):
            for j in range(i+1, len(key_points)):
                dist = np.linalg.norm(key_points[i] - key_points[j])
                features.append(dist)
        return features

    def compute_angles(self, landmarks):
        features = []
        for finger in self.FINGERS:
            for i in range(len(finger) - 2):
                p1 = landmarks[finger[i]]
                p2 = landmarks[finger[i+1]]
                p3 = landmarks[finger[i+2]]
                v1 = p1 - p2
                v2 = p3 - p2
                cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1)
                                              * np.linalg.norm(v2) + 1e-6)
                angle = np.arccos(np.clip(cos_angle, -1, 1))
                features.append(angle)
        return features

    def compute_finger_states(self, landmarks):
        features = []
        for finger in self.FINGERS:
            tip = landmarks[finger[-1]]
            base = landmarks[finger[0]]
            extension = np.linalg.norm(tip - base)
            features.append(extension)
            finger_length = 0
            for i in range(len(finger) - 1):
                bone_length = np.linalg.norm(
                    landmarks[finger[i+1]] - landmarks[finger[i]])
                finger_length += bone_length
            features.append(finger_length)
        return features

    def compute_palm_features(self, landmarks):
        features = []
        wrist = landmarks[0]
        index_mcp = landmarks[5]
        pinky_mcp = landmarks[17]
        palm_width = np.linalg.norm(index_mcp - pinky_mcp)
        features.append(palm_width)
        palm_center = (index_mcp + pinky_mcp) / 2
        palm_length = np.linalg.norm(palm_center - wrist)
        features.append(palm_length)
        features.append(palm_width / (palm_length + 1e-6))
        return features

    def compute_spatial_relations(self, landmarks):
        features = []
        fingertips = [landmarks[4], landmarks[8],
                      landmarks[12], landmarks[16], landmarks[20]]
        for i in range(len(fingertips) - 1):
            dist = np.linalg.norm(fingertips[i] - fingertips[i+1])
            features.append(dist)
        for i in range(len(fingertips) - 1):
            height_diff = fingertips[i][1] - fingertips[i+1][1]
            features.append(height_diff)
        max_spread = 0
        for i in range(len(fingertips)):
            for j in range(i+1, len(fingertips)):
                spread = np.linalg.norm(fingertips[i] - fingertips[j])
                max_spread = max(max_spread, spread)
        features.append(max_spread)
        return features

    def extract_all_features(self, landmarks_raw):
        landmarks = self.normalize_landmarks(landmarks_raw)
        norm_flat = landmarks.flatten()
        distances = self.compute_distances(landmarks)
        angles = self.compute_angles(landmarks)
        finger_states = self.compute_finger_states(landmarks)
        palm_features = self.compute_palm_features(landmarks)
        spatial = self.compute_spatial_relations(landmarks)
        return np.concatenate([norm_flat, distances, angles, finger_states, palm_features, spatial])

    def close(self):
        self.hands.close()


class ImprovedWordFormation:
    def __init__(self):
        self.sentence = []
        self.current_word = ""
        self.last_added_letter = None
        self.last_added_time = 0
        self.confirmation_delay = 2.0
        self.duplicate_delay = 0.8
        self.current_letter = None
        self.current_letter_start_time = 0
        self.letter_confirmed = False

    def update_detection(self, letter, confidence):
        current_time = time.time()

    # New letter detected
        if letter != self.current_letter:
            self.current_letter = letter
            self.current_letter_start_time = current_time
            self.letter_confirmed = False
            return False

    # Time the current letter has been held
        hold_duration = current_time - self.current_letter_start_time

    # Only confirm after confirmation_delay
        if hold_duration >= self.confirmation_delay and not self.letter_confirmed:
            # Allow repeated letter if it is a "new instance" (hand was away briefly)
            if letter == self.last_added_letter:
                # Require at least duplicate_delay time has passed since last addition
                if current_time - self.last_added_time < self.duplicate_delay:
                    return False

        # Confirm this letter
            self.letter_confirmed = True
            added = self._add_letter(letter)
            if added:
                self.last_added_letter = letter
                self.last_added_time = current_time
            # Reset current_letter to None so same letter can be added again
                self.current_letter = None
            return added

        return False

    def _add_letter(self, letter):
        if letter == 'space':
            if self.current_word:
                self.sentence.append(self.current_word)
                self.current_word = ""
                return True
        elif letter == 'del':
            if self.current_word:
                self.current_word = self.current_word[:-1]
            elif self.sentence:
                self.sentence.pop()
            return True
        else:
            self.current_word += letter
            print(f"✓ Added: {letter} → Word: {self.current_word}")
            return True
        return False

    def get_hold_progress(self):
        if self.current_letter is None:
            return 0.0
        current_time = time.time()
        hold_duration = current_time - self.current_letter_start_time
        return min(hold_duration / self.confirmation_delay, 1.0)

    def get_display_sentence(self):
        full_sentence = " ".join(self.sentence)
        if self.current_word:
            full_sentence += (" " if full_sentence else "") + \
                self.current_word + "_"
        return full_sentence if full_sentence else "Start signing..."

    def get_current_word(self):
        return self.current_word + "_" if self.current_word else "[empty]"

    def clear_all(self):
        self.sentence = []
        self.current_word = ""
        self.last_added_letter = None
        self.letter_confirmed = False


class StableSmoother:
    def __init__(self, window_size=12):
        self.window_size = window_size
        self.predictions = deque(maxlen=window_size)
        self.confidences = deque(maxlen=window_size)

    def add(self, letter, confidence):
        self.predictions.append(letter)
        self.confidences.append(confidence)

    def get_stable_prediction(self):
        if len(self.predictions) < 6:
            return None, 0.0
        votes = {}
        for letter, conf in zip(self.predictions, self.confidences):
            votes[letter] = votes.get(letter, 0) + conf
        best_letter = max(votes, key=votes.get)
        avg_conf = votes[best_letter] / len(self.predictions)
        recent_6 = list(self.predictions)[-6:]
        consistency = recent_6.count(best_letter) / 6.0
        if consistency >= 0.6 and avg_conf >= 0.65:
            return best_letter, avg_conf * consistency
        return None, 0.0

    def reset(self):
        self.predictions.clear()
        self.confidences.clear()


def draw_progress_bar(frame, x, y, width, progress, color=(0, 255, 0)):
    cv2.rectangle(frame, (x, y), (x + width, y + 20), (50, 50, 50), -1)
    filled_width = int(width * progress)
    cv2.rectangle(frame, (x, y), (x + filled_width, y + 20), color, -1)
    cv2.rectangle(frame, (x, y), (x + width, y + 20), color, 2)
    cv2.putText(frame, f"{int(progress * 100)}%", (x + width + 10, y + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def main():
    print("\n" + "="*70)
    print("FINAL PERFECT SIGN LANGUAGE SYSTEM (NO SPEECH)")
    print("="*70)

    try:
        model = keras.models.load_model(
            'sign_language_ultimate.h5',
            custom_objects={
                'TransformerBlock': TransformerBlock,
                'AdamW': AdamW      # <-- ADD THIS LINE
            }
        )

        label_classes = np.load(
            'label_classes_ultimate.npy', allow_pickle=True)

        with open('feature_scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)

        print("✓ Model loaded")

    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return

    extractor = UltimateLandmarkExtractor()
    smoother = StableSmoother(window_size=12)
    word_system = ImprovedWordFormation()

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("❌ Cannot open webcam")
        return

    print("\nSystem ready. Press [c] to clear, [q] to quit.\n")

    prev_time = time.time()
    fps_history = deque(maxlen=30)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, c = frame.shape
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time + 1e-6)
        fps_history.append(fps)
        prev_time = curr_time

        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = extractor.hands.process(image_rgb)
        detected_letter = None

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(
                    color=(0, 255, 0), thickness=2, circle_radius=3),
                mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=3)
            )

            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])

            orientation = extractor.detect_hand_orientation(landmarks)
            if orientation == 'back':
                landmarks = extractor.mirror_landmarks(landmarks)

            features = extractor.extract_all_features(landmarks)
            features_scaled = scaler.transform(features.reshape(1, -1))

            prediction = model.predict(features_scaled, verbose=0)
            predicted_idx = np.argmax(prediction)
            confidence = prediction[0][predicted_idx]
            predicted_letter = label_classes[predicted_idx]

            smoother.add(predicted_letter, confidence)
            stable_letter, stable_conf = smoother.get_stable_prediction()
            if stable_letter:
                detected_letter = stable_letter
                word_system.update_detection(stable_letter, stable_conf)
        else:
            smoother.reset()

        cv2.rectangle(frame, (10, 10), (450, 200), (40, 40, 40), -1)
        cv2.rectangle(frame, (10, 10), (450, 200), (0, 255, 0), 3)
        cv2.putText(frame, "DETECTING:", (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

        if detected_letter:
            display_text = detected_letter.upper()
            if detected_letter == 'space':
                display_text = "[SPACE]"
            elif detected_letter == 'del':
                display_text = "[DEL]"
            cv2.putText(frame, display_text, (20, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 255, 0), 5)
            draw_progress_bar(frame, 20, 170, 400,
                              word_system.get_hold_progress())
        else:
            cv2.putText(frame, "No gesture", (20, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (100, 100, 100), 3)

        cv2.rectangle(frame, (10, 220), (450, 340), (60, 40, 80), -1)
        cv2.rectangle(frame, (10, 220), (450, 340), (255, 200, 0), 3)
        cv2.putText(frame, "CURRENT WORD:", (20, 255),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        current_word_display = word_system.get_current_word()
        font_scale = 1.8 if len(current_word_display) < 10 else 1.2
        cv2.putText(frame, current_word_display, (20, 310),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 0), 3)

        sentence_x = 470
        cv2.rectangle(frame, (sentence_x, 10),
                      (w - 10, h - 150), (20, 20, 20), -1)
        cv2.rectangle(frame, (sentence_x, 10),
                      (w - 10, h - 150), (0, 255, 0), 3)
        cv2.putText(frame, "SENTENCE", (sentence_x + 20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(frame, word_system.get_display_sentence(), (sentence_x + 20, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        cv2.rectangle(frame, (0, h - 70), (w, h), (0, 0, 0), -1)
        cv2.putText(frame, f"FPS: {np.mean(fps_history):.1f}  |  [c]Clear  |  [q]Quit",
                    (10, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow('Perfect Sign Language System (No Speech)', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            word_system.clear_all()
            print("🔄 Cleared current word and sentence.")
            smoother.reset()

    cap.release()
    cv2.destroyAllWindows()
    extractor.close()
    print("\n✅ System closed successfully.")


if __name__ == "__main__":
    main()
