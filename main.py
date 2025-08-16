import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

# --- SUPPRESS TENSORFLOW WARNINGS ---
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # hides INFO and WARNING messages

# --- PARAMETERS ---
IMG_SIZE = 128
train_dir = 'dataset/train'
test_dir = 'dataset/test'

# --- SAFE IMAGE LOADING FUNCTION ---
def load_data(data_dir):
    images = []
    labels = []
    for label, category in enumerate(['normal', 'tumor']):
        path = os.path.join(data_dir, category)
        if not os.path.exists(path):
            print(f"Folder not found: {path}")
            continue
        img_files = os.listdir(path)
        if len(img_files) == 0:
            print(f"No images found in: {path}")
        for img_file in img_files:
            img_path = os.path.join(path, img_file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                print(f"Cannot read image: {img_path}")
                continue
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            images.append(img)
            labels.append(label)
    if len(labels) == 0:
        raise ValueError(f"No images loaded from {data_dir}. Check folder paths and image formats.")
    images = np.array(images).reshape(-1, IMG_SIZE, IMG_SIZE, 1)/255.0
    labels = to_categorical(labels)
    return images, labels

# --- LOAD DATA ---
print("Loading training data...")
X_train, y_train = load_data(train_dir)
print(f"Training images loaded: {len(X_train)}")
print(f"Training labels loaded: {len(y_train)}")

print("Loading test data...")
X_test, y_test = load_data(test_dir)
print(f"Test images loaded: {len(X_test)}")
print(f"Test labels loaded: {len(y_test)}")

# --- BUILD CNN MODEL ---
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE,1)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(2, activation='softmax')
])
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
print(model.summary())

# --- TRAIN THE MODEL ---
history = model.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.2)

# --- EVALUATE THE MODEL ---
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {accuracy*100:.2f}%")

# --- PREDICT ON NEW IMAGE ---
def predict_image(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Cannot read image: {img_path}")
        return
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.reshape(1, IMG_SIZE, IMG_SIZE, 1)/255.0
    pred = model.predict(img)
    classes = ['Normal', 'Tumor']
    print(f"Prediction for {img_path}: {classes[np.argmax(pred)]}")

# --- EXAMPLES: Predict on test images ---
predict_image('dataset/test/tumor/tumor.jpg')
predict_image('dataset/test/normal/testtumor.png')

# --- VISUALIZE TRAINING HISTORY ---
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.legend()
plt.show()
