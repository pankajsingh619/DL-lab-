
import tensorflow as tf
from tensorflow.keras.applications import ResNet50, EfficientNetB0
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import cv2


dataset_path = r"C:\Users\avane\Downloads\jelly fish"

# =============================================
# IMAGE SETTINGS
# =============================================
img_size = (224, 224)
batch_size = 32
seed = 42

# =============================================
# DATA LOADING + AUGMENTATION
# =============================================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_gen = train_datagen.flow_from_directory(
    dataset_path,
    target_size=img_size,
    batch_size=batch_size,
    class_mode="sparse",
    subset="training",
    shuffle=True,
    seed=seed
)

val_gen = val_datagen.flow_from_directory(
    dataset_path,
    target_size=img_size,
    batch_size=batch_size,
    class_mode="sparse",
    subset="validation",
    shuffle=False
)

class_names = list(train_gen.class_indices.keys())
num_classes = len(class_names)

print("\nDetected Classes:", class_names)

# =============================================
# MODEL CREATOR
# =============================================
def build_model(base_model, num_classes, lr=1e-4):
    base_model.trainable = False
    x = GlobalAveragePooling2D()(base_model.output)
    x = Dropout(0.4)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.3)(x)
    output = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=output)
    model.compile(
        optimizer=Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

# =============================================
# LOAD MODELS
# =============================================
models = {
    "ResNet50": ResNet50(weights="imagenet", include_top=False, input_shape=(224,224,3)),
    "EfficientNetB0": EfficientNetB0(weights="imagenet", include_top=False, input_shape=(224,224,3), classes=1000)
}

histories = {}
trained_models = {}

# =============================================
# TRAIN BOTH MODELS
# =============================================
for name, base_model in models.items():
    print(f"\n🔥 Training {name} ...")
    model = build_model(base_model, num_classes)
    history = model.fit(
        train_gen,
        epochs=8,
        validation_data=val_gen
    )
    trained_models[name] = model
    histories[name] = history

# =============================================
# FINE-TUNE EFFICIENTNET FOR BETTER ACCURACY
# =============================================
print("\n🚀 Fine-tuning EfficientNetB0 ...")
eff_base = models["EfficientNetB0"]
eff_model = trained_models["EfficientNetB0"]

eff_base.trainable = True
for layer in eff_base.layers[:-40]:
    layer.trainable = False

eff_model.compile(
    optimizer=Adam(1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

ft_history = eff_model.fit(
    train_gen,
    epochs=4,
    validation_data=val_gen
)

# merge histories
for k, v in ft_history.history.items():
    histories["EfficientNetB0"].history[k].extend(v)

# =============================================
# SELECT BEST MODEL
# =============================================
print("\nEvaluating Models...\n")
results = {}

for name, model in trained_models.items():
    loss, acc = model.evaluate(val_gen, verbose=0)
    results[name] = acc
    print(f"{name}: {acc*100:.2f}% accuracy")

best_name = max(results, key=results.get)
best_model = trained_models[best_name]

print(f"\n🏆 BEST MODEL: {best_name} ({results[best_name]*100:.2f}% accuracy)")

# =============================================
# CONFUSION MATRIX
# =============================================
pred_probs = best_model.predict(val_gen)
y_pred = np.argmax(pred_probs, axis=1)
y_true = val_gen.classes

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names)
plt.title(f"Confusion Matrix ({best_name})")
plt.show()

print("\nClassification Report:\n")
print(classification_report(y_true, y_pred, target_names=class_names))

# =============================================
# ACCURACY GRAPH
# =============================================
plt.figure(figsize=(10,5))
for name, history in histories.items():
    plt.plot(history.history['val_accuracy'], label=f"{name}_val_acc")

plt.title("Validation Accuracy Over Epochs")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

# =============================================
# LOSS GRAPH
# =============================================
plt.figure(figsize=(10,5))
for name, history in histories.items():
    plt.plot(history.history['val_loss'], label=f"{name}_val_loss")

plt.title("Validation Loss Over Epochs")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.show()

# =============================================
# GRAD-CAM
# =============================================
def gradcam(model, img_array, layer_name):
    grad_model = tf.keras.models.Model([model.inputs], 
                                       [model.get_layer(layer_name).output, model.output])

    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_array)
        class_idx = tf.argmax(preds[0])
        loss = preds[:, class_idx]

    grads = tape.gradient(loss, conv_out)[0]
    pooled_grads = tf.reduce_mean(grads, axis=(0,1))
    conv_out = conv_out[0]

    for i in range(conv_out.shape[-1]):
        conv_out[:,:,i] *= pooled_grads[i]

    heatmap = np.mean(conv_out, axis=-1)
    heatmap = np.maximum(heatmap, 0)
    heatmap /= np.max(heatmap) + 1e-8

    return heatmap

# pick one validation image
val_batch, _ = next(iter(val_gen))
img = val_batch[0]
input_img = np.expand_dims(img, axis=0)

# find last conv layer
last_conv_layer = None
for layer in reversed(best_model.layers):
    if isinstance(layer, tf.keras.layers.Conv2D):
        last_conv_layer = layer.name
        break

heatmap = gradcam(best_model, input_img, last_conv_layer)

plt.imshow(heatmap, cmap='jet')
plt.title("Grad-CAM Heatmap")
plt.colorbar()
plt.show()
