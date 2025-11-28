import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# -----------------------------
# TRANSFORMS
# -----------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# -----------------------------
# LOAD MNIST DATA
# -----------------------------
train_data = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_data = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)


# -----------------------------
# CNN MODEL
# -----------------------------
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(-1, 64 * 7 * 7)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# -----------------------------
# CREATE MODEL
# -----------------------------
model = CNN()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)


# -----------------------------
# TRAINING LOOP
# -----------------------------
for epoch in range(3):
    loss_sum = 0
    for images, labels in train_loader:
        optimizer.zero_grad()
        pred = model(images)
        loss = criterion(pred, labels)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item()

    print(f"Epoch {epoch+1}, Loss: {loss_sum:.4f}")


# -----------------------------
# TESTING ACCURACY
# -----------------------------
correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print("Accuracy:", correct / total * 100)


# -----------------------------
# FINAL OUTPUT LIKE YOUR SLIDE
# -----------------------------
def final_output_display():
    # Get a batch from the test set
    data_iter = iter(test_loader)
    images, labels = next(data_iter)

    images = images[:9]
    labels = labels[:9]

    # Model predictions
    with torch.no_grad():
        outputs = model(images)
        _, preds = torch.max(outputs, 1)

    # Layout: 4 rows x 4 columns grid
    fig = plt.figure(figsize=(12, 6))
    grid = plt.GridSpec(4, 4, wspace=0.5, hspace=1)

    # Title section
    ax_title = fig.add_subplot(grid[0, :3])
    ax_title.axis('off')
    ax_title.text(0.5, 0.5, "MNST dataset", fontsize=22, ha='center', va='center')

    # 3×3 images section
    count = 0
    for r in range(1, 4):
        for c in range(3):
            ax = fig.add_subplot(grid[r, c])
            ax.imshow(images[count].numpy().squeeze(), cmap='gray')
            ax.set_title(f"{preds[count].item()} ({labels[count].item()})", fontsize=10)
            ax.axis('off')
            count += 1

    # Right-side Task text
    ax_text = fig.add_subplot(grid[:, 3])
    ax_text.axis('off')
    ax_text.text(0.2, 0.7, "Task", fontsize=20, fontweight="bold")
    ax_text.text(0.05, 0.5,
                 "To develop an automatic\nalgorithm for MNIST data\nclassification.",
                 fontsize=14)

    plt.show()


# SHOW FINAL OUTPUT
final_output_display()
