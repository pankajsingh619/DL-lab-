import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

# ===============================
# PART 1 — ACTIVATION VISUALIZATION
# ===============================

# Generate input range
x = np.linspace(-5, 5, 400)

# Activation functions
sigmoid = 1 / (1 + np.exp(-x))
tanh = np.tanh(x)
relu = np.maximum(0, x)
leaky_relu = np.where(x > 0, x, 0.1 * x)

# Plotting function
def plot_activation(x, y, title):
    plt.figure()
    plt.plot(x, y)
    plt.title(title)
    plt.xlabel("Input")
    plt.ylabel("Output")
    plt.grid(True)
    plt.show()

# Show all activation graphs
plot_activation(x, sigmoid, "Sigmoid Activation Function")
plot_activation(x, tanh, "Tanh Activation Function")
plot_activation(x, relu, "ReLU Activation Function")
plot_activation(x, leaky_relu, "Leaky ReLU Activation Function")



# ===============================
# PART 2 — MLP IMPLEMENTATION
# ===============================

class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, activation_fn):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.activation = activation_fn
        self.fc2 = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        x = self.activation(self.fc1(x))
        x = self.fc2(x)
        return x

# Model with ReLU activation
model = MLP(input_size=2, hidden_size=16, output_size=2, activation_fn=nn.ReLU())

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Dummy data
X = torch.randn(100, 2)
y = torch.randint(0, 2, (100,))

# ===============================
# PART 3 — TRAINING LOOP
# ===============================

losses = []
for epoch in range(100):
    optimizer.zero_grad()
    
    outputs = model(X)
    loss = criterion(outputs, y)
    
    loss.backward()
    optimizer.step()
    
    losses.append(loss.item())

# ===============================
# PART 4 — LOSS CURVE VISUALIZATION
# ===============================

plt.figure()
plt.plot(losses)
plt.title("Loss Function Convergence")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.grid(True)
plt.show()
