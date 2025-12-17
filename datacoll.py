import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Define the path to your dataset
DATA_DIR = 'data'
IMG_SIZE = 64
NUM_CLASSES = len(os.listdir(DATA_DIR))
SEED = 42  # For reproducibility

# 1. Load and Preprocess the Dataset
def load_and_preprocess_data(data_dir, img_size):
    images = []
    labels = []
    class_names = sorted(os.listdir(data_dir))
    class_to_index = {name: i for i, name in enumerate(class_names)}

    for class_name in class_names:
        class_path = os.path.join(data_dir, class_name)
        if os.path.isdir(class_path):
            for img_name in os.listdir(class_path):
                if img_name.endswith('.png'):
                    img_path = os.path.join(class_path, img_name)
                    try:
                        img = cv2.imread(img_path)
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert to RGB
                        img = cv2.resize(img, (img_size, img_size))
                        images.append(img)
                        labels.append(class_to_index[class_name])
                    except Exception as e:
                        print(f"Error loading image: {img_path} - {e}")

    images = np.array(images) / 255.0  # Normalize pixel values
    labels = np.array(labels)
    labels = to_categorical(labels, num_classes=NUM_CLASSES)  # One-hot encode labels

    return images, labels, class_names

images, labels, class_names = load_and_preprocess_data(DATA_DIR, IMG_SIZE)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(images, labels, test_size=0.2, random_state=SEED, stratify=labels)

# Data Augmentation (optional but recommended)
datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)
datagen.fit(X_train)

# 2. Build the CNN Model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(NUM_CLASSES, activation='softmax')
])

# 3. Compile the Model
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# 4. Train the Model
epochs = 20  # Adjust as needed
batch_size = 32

history = model.fit(
    datagen.flow(X_train, y_train, batch_size=batch_size),
    epochs=epochs,
    validation_data=(X_test, y_test)
)

# 5. Evaluate the Model
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy:.4f}")

# 6. Real-time Detection (Conceptual - Requires Webcam Integration)
def predict_sign(model, image, img_size, class_names):
    img = cv2.resize(image, (img_size, img_size))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)  # Add batch dimension
    prediction = model.predict(img)
    predicted_class_index = np.argmax(prediction)
    predicted_sign = class_names[predicted_class_index]
    confidence = prediction[0][predicted_class_index]
    return predicted_sign, confidence

# --- Real-time Detection Loop (Requires Webcam and Hand Detection) ---
# import mediapipe as mp

# mp_hands = mp.solutions.hands
# hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)

# cap = cv2.VideoCapture(0)

# while cap.isOpened():
#     ret, frame = cap.read()
#     if not ret:
#         continue

#     frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#     results = hands.process(frame_rgb)

#     if results.multi_hand_landmarks:
#         for hand_landmarks in results.multi_hand_landmarks:
#             # Extract the bounding box of the hand (you'll need to implement this)
#             # cropped_hand_image = ...

#             # Assuming you have a cropped hand image
#             if cropped_hand_image is not None and cropped_hand_image.shape[0] > 0 and cropped_hand_image.shape[1] > 0:
#                 predicted_sign, confidence = predict_sign(model, cropped_hand_image, IMG_SIZE, class_names)
#                 cv2.putText(frame, f"Predicted: {predicted_sign} ({confidence:.2f})", (10, 50),
#                             cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

#             mp_drawing = mp.solutions.drawing_utils
#             mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

#     cv2.imshow("Real-time Sign Language Detection", frame)

#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# cap.release()
# cv2.destroyAllWindows()
