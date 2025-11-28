import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

# Toy dataset
X = torch.randn(100, 2)
y = (X[:,0]*X[:,1] > 0).long()  # XOR-like problem

class SimpleNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
            nn.Linear(16, 2)
        )
    def forward(self,x): return self.fc(x)

loss_fn = nn.CrossEntropyLoss()
epochs = 50
histories = {}

optimizers = ["SGD", "Momentum", "Adam"]

for name in optimizers:
    model = SimpleNN()
    if name == "SGD":
        optimizer = optim.SGD(model.parameters(), lr=0.1)
    elif name == "Momentum":
        optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    elif name == "Adam":
        optimizer = optim.Adam(model.parameters(), lr=0.1)

    losses = []
    for epoch in range(epochs):
        y_pred = model(X)
        loss = loss_fn(y_pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    histories[name] = losses

# Plot results
for name, losses in histories.items():
    plt.plot(losses, label=name)
plt.legend()
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Optimizer Comparison")
plt.show()
