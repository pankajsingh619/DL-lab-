# Experiment 08 - CNN for MNIST CSV (Kaggle Digit Recognizer)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# 1) Load data using YOUR PATH
train = pd.read_csv(r"C:\Users\avane\Downloads\digit-recognizer\train.csv")
test  = pd.read_csv(r"C:\Users\avane\Downloads\digit-recognizer\test.csv")

print("Train shape:", train.shape)
print("Test shape:", test.shape)

# 2) Prepare X and y
Y = train['label']
X = train.drop(['label'], axis=1)

# Normalize pixel values
X = X / 255.0
test = test / 255.0

# Reshape into (n, 28, 28, 1)
X = X.values.reshape(-1, 28, 28, 1)
test = test.values.reshape(-1, 28, 28, 1)

# One-hot encode labels
from tensorflow.keras.utils import to_categorical
Y = to_categorical(Y, num_classes=10)

# Train–Validation Split
from sklearn.model_selection import train_test_split
X_train, X_val, Y_train, Y_val = train_test_split(X, Y, test_size=0.1, random_state=2)

# Show sample image
plt.figure(figsize=(4,4))
plt.imshow(X_train[0][:,:,0], cmap='gray')
plt.title("Sample training image")
plt.axis('off')
plt.show()


# ---------------- CNN MODEL ----------------
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPool2D, Dense, Dropout, Flatten
from tensorflow.keras.optimizers import Adam

model = Sequential()

model.add(Conv2D(filters=8, kernel_size=(5,5), padding='Same', activation='relu', input_shape=(28,28,1)))
model.add(MaxPool2D(pool_size=(2,2)))
model.add(Dropout(0.25))

model.add(Conv2D(filters=16, kernel_size=(3,3), padding='Same', activation='relu'))
model.add(MaxPool2D(pool_size=(2,2), strides=(2,2)))
model.add(Dropout(0.25))

model.add(Flatten())
model.add(Dense(256, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(10, activation='softmax'))

# Compile
optimizer = Adam(lr=0.001)
model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()


# ---------------- DATA AUGMENTATION ----------------
from tensorflow.keras.preprocessing.image import ImageDataGenerator
datagen = ImageDataGenerator(
    rotation_range=5,
    zoom_range=0.1,
    width_shift_range=0.1,
    height_shift_range=0.1
)
datagen.fit(X_train)


# ---------------- TRAINING ----------------
epochs = 10
batch_size = 250

history = model.fit(
    datagen.flow(X_train, Y_train, batch_size=batch_size),
    epochs=epochs,
    validation_data=(X_val, Y_val),
    steps_per_epoch=X_train.shape[0] // batch_size
)


# ---------------- LOSS CURVES ----------------
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Training vs Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()


# ---------------- CONFUSION MATRIX ----------------
from sklearn.metrics import confusion_matrix

Y_pred = model.predict(X_val)
Y_pred_classes = np.argmax(Y_pred, axis=1)
Y_true = np.argmax(Y_val, axis=1)

cm = confusion_matrix(Y_true, Y_pred_classes)

plt.figure(figsize=(8,7))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.show()


# ---------------- FINAL ACCURACY ----------------
val_loss, val_acc = model.evaluate(X_val, Y_val, verbose=0)
print(f"\nValidation Accuracy: {val_acc*100:.2f}%")
print(f"Validation Loss: {val_loss:.4f}")


# ---------------- PREPARE SUBMISSION (FOR KAGGLE) ----------------
print("\nGenerating submission.csv ...")

# Predict on Kaggle test dataset
preds = model.predict(test)

# Convert probabilities → labels
preds_classes = np.argmax(preds, axis=1)

# Create submission DataFrame
submission = pd.DataFrame({
    'ImageId': np.arange(1, len(preds_classes)+1),
    'Label': preds_classes
})

# Save output CSV file
submission.to_csv('submission.csv', index=False)

print("Done! submission.csv CREATED SUCCESSFULLY!")
