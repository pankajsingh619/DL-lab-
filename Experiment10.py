import os
import xml.etree.ElementTree as ET
import numpy as np
import cv2
import tensorflow as tf
import matplotlib.pyplot as plt

# -------------------------
# UPDATE THESE PATHS
# -------------------------
DATASET_DIR = r"C:\Users\avane\Downloads\kangaroo-master"
SAVE_DIR = r"C:\Users\avane\OneDrive - UPES\Deeplearning"

IMAGES_DIR = os.path.join(DATASET_DIR, "images")
ANNOTS_DIR = os.path.join(DATASET_DIR, "annots")

images = []
masks = []

print("Loading dataset (fixed XML loader)...")

for annot_file in os.listdir(ANNOTS_DIR):

    xml_path = os.path.join(ANNOTS_DIR, annot_file)
    if not os.path.isfile(xml_path):
        continue

    # parse XML
    tree = ET.parse(xml_path)
    root = tree.getroot()

    image_filename = root.find("filename").text

    img_path = os.path.join(IMAGES_DIR, image_filename)
    if not os.path.exists(img_path):
        print("Image missing for:", image_filename)
        continue

    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    h, w, _ = img.shape
    mask = np.zeros((h, w), dtype=np.uint8)

    # extract all boxes
    for obj in root.findall("object"):
        box = obj.find("bndbox")
        xmin = int(box.find("xmin").text)
        ymin = int(box.find("ymin").text)
        xmax = int(box.find("xmax").text)
        ymax = int(box.find("ymax").text)
        mask[ymin:ymax, xmin:xmax] = 1

    # resize
    img = cv2.resize(img, (128, 128))
    mask = cv2.resize(mask, (128, 128))

    images.append(img)
    masks.append(mask)

images = np.array(images) / 255.0
masks = np.array(masks)
masks = np.expand_dims(masks, -1)

print("Loaded:", images.shape, masks.shape)

if len(images) == 0:
    print("\n ERROR: No data loaded. Fix paths or dataset.")
    exit()

# -------------------------
# BUILD U-NET
# -------------------------
def conv_block(x, filters):
    x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    return x

inputs = tf.keras.Input(shape=(128,128,3))

c1 = conv_block(inputs, 32)
p1 = tf.keras.layers.MaxPooling2D()(c1)

c2 = conv_block(p1, 64)
p2 = tf.keras.layers.MaxPooling2D()(c2)

c3 = conv_block(p2, 128)

u1 = tf.keras.layers.UpSampling2D()(c3)
u1 = tf.keras.layers.Concatenate()([u1, c2])
c4 = conv_block(u1, 64)

u2 = tf.keras.layers.UpSampling2D()(c4)
u2 = tf.keras.layers.Concatenate()([u2, c1])
c5 = conv_block(u2, 32)

output = tf.keras.layers.Conv2D(1, 1, activation="sigmoid")(c5)

model = tf.keras.Model(inputs, output)
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

print(model.summary())

# -------------------------
# TRAIN
# -------------------------
history = model.fit(images, masks, epochs=5, batch_size=4)

# -------------------------
# PREDICT
# -------------------------
idx = np.random.randint(0, len(images))
test_img = images[idx]
test_mask = masks[idx]

pred = model.predict(np.expand_dims(test_img, axis=0))[0]
pred = pred.squeeze()

# -------------------------
# VISUALIZE
# -------------------------
plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.title("Image")
plt.imshow(test_img)

plt.subplot(1,3,2)
plt.title("True Mask")
plt.imshow(test_mask[:,:,0], cmap='gray')

plt.subplot(1,3,3)
plt.title("Predicted Mask")
plt.imshow(pred, cmap='gray')

plt.show()
