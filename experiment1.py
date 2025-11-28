#TensorFlow Example
import tensorflow as tf
print("TensorFlow version:", tf.__version__)

# Simple model
model = tf.keras.Sequential([
    tf.keras.layers.Dense(5, input_shape=(3,), activation='relu')
])

# Dummy input
x = tf.constant([[1.0, 2.0, 3.0]])
y = model(x)

print("Model summary:")
model.summary()

print("Output for dummy input:", y.numpy())



#Keras Example
import keras
from keras.models import Sequential
from keras.layers import Dense
import numpy as np

print('Keras version:', keras.__version__)

# Create model
model = Sequential([Dense(5, input_dim=3, activation='relu')])

# Dummy input
x = np.array([[1.0, 2.0, 3.0]])
y = model(x)

print('Model summary:')
model.summary()

print('Output for dummy input:', y.numpy())



#PyTorch Example

import torch
import torch.nn as nn

print("PyTorch version:", torch.__version__)

# Simple model
model = nn.Sequential(
    nn.Linear(3, 5),
    nn.ReLU()
)

# Dummy input
x = torch.tensor([[1.0, 2.0, 3.0]])
y = model(x)

print("Model architecture:\n", model)
print("Output for dummy input:", y.detach().numpy())


