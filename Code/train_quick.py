import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import os
from tqdm import tqdm
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dropout, Dense, BatchNormalization, GlobalAveragePooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

print("🚀 Starting Deepfake Detection Model Training...")

# Define paths
real = "real_and_fake_face_detection/real_and_fake_face/training_real/"
fake = "real_and_fake_face_detection/real_and_fake_face/training_fake/"

# Check if directories exist
if not os.path.exists(real) or not os.path.exists(fake):
    print("❌ Error: Dataset directories not found!")
    print(f"Looking for: {real} and {fake}")
    exit(1)

# Load image paths
real_path = os.listdir(real)
fake_path = os.listdir(fake)

print(f"📊 Dataset Info:")
print(f"Real images: {len(real_path)}")
print(f"Fake images: {len(fake_path)}")

if len(real_path) == 0 or len(fake_path) == 0:
    print("❌ Error: No images found in dataset directories!")
    exit(1)

# Data augmentation
print("🔄 Setting up data generators...")
dataset_path = "real_and_fake_face_detection/real_and_fake_face"
data_with_aug = ImageDataGenerator(
    horizontal_flip=True,
    vertical_flip=False,
    rescale=1./255,
    validation_split=0.2
)

train = data_with_aug.flow_from_directory(
    dataset_path,
    class_mode="binary",
    target_size=(96, 96),
    batch_size=4,  # Smaller batch size for small dataset
    subset="training"
)

val = data_with_aug.flow_from_directory(
    dataset_path,
    class_mode="binary",
    target_size=(96, 96),
    batch_size=4,
    subset="validation"
)

print(f"Training samples: {train.samples}")
print(f"Validation samples: {val.samples}")

# MobileNetV2 model
print("🧠 Building model...")
mnet = MobileNetV2(include_top=False, weights="imagenet", input_shape=(96, 96, 3))
tf.keras.backend.clear_session()

model = Sequential([
    mnet,
    GlobalAveragePooling2D(),
    Dense(512, activation="relu"),
    BatchNormalization(),
    Dropout(0.3),
    Dense(128, activation="relu"),
    Dropout(0.1),
    Dense(2, activation="softmax")
])

model.layers[0].trainable = False
model.compile(loss="sparse_categorical_crossentropy", optimizer="adam", metrics=["accuracy"])

print("📋 Model Summary:")
model.summary()

# Training with reduced epochs for testing
print("🏋️ Starting training...")
def scheduler(epoch):
    if epoch <= 2:
        return 0.001
    elif epoch > 2 and epoch <= 5:
        return 0.0001
    else:
        return 0.00001

lr_callbacks = tf.keras.callbacks.LearningRateScheduler(scheduler)
epochs = 5  # Reduced for testing

try:
    hist = model.fit(
        train,
        epochs=epochs,
        callbacks=[lr_callbacks],
        validation_data=val,
        verbose=1
    )
    
    print("✅ Training completed successfully!")
    
    # Save model
    model.save('deepfake_detection_model.h5')
    print("💾 Model saved as 'deepfake_detection_model.h5'")
    
    # Create simple training plots
    print("📈 Creating training plots...")
    
    train_loss = hist.history['loss']
    val_loss = hist.history['val_loss']
    train_acc = hist.history['accuracy']
    val_acc = hist.history['val_accuracy']
    xc = range(epochs)
    
    # Loss plot
    plt.figure(figsize=(7, 5))
    plt.plot(xc, train_loss, label='Train Loss')
    plt.plot(xc, val_loss, label='Validation Loss')
    plt.xlabel('Number of Epochs')
    plt.ylabel('Loss')
    plt.title('Train Loss vs Validation Loss')
    plt.grid(True)
    plt.legend()
    plt.savefig('Figure_1.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Accuracy plot
    plt.figure(figsize=(7, 5))
    plt.plot(xc, train_acc, label='Train Accuracy')
    plt.plot(xc, val_acc, label='Validation Accuracy')
    plt.xlabel('Number of Epochs')
    plt.ylabel('Accuracy')
    plt.title('Train Accuracy vs Validation Accuracy')
    plt.grid(True)
    plt.legend(loc='lower right')
    plt.savefig('Figure_2.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print("📊 Training plots saved!")
    print(f"Final Training Accuracy: {train_acc[-1]:.4f}")
    print(f"Final Validation Accuracy: {val_acc[-1]:.4f}")
    
except Exception as e:
    print(f"❌ Training failed: {str(e)}")
    exit(1)

print("🎉 All done! You can now run:")
print("  - python predict.py (for predictions)")
print("  - streamlit run app.py (for web app)")