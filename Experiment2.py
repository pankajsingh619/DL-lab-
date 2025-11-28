# experiment2_all_in_one.py
# All parts in one file: Perceptron (AND), FFNN-from-scratch (XOR), MLP (digits dataset)
# Requirements: numpy, scikit-learn

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# ---------------------------
# Part A: Single Perceptron (AND)
# ---------------------------
def step(x):
    return 1 if x >= 0 else 0

def perceptron_and(x1, x2, w=None, b=None):
    # weights default set to implement AND: w = [1,1], b = -1.5
    if w is None: w = np.array([1.0, 1.0])
    if b is None: b = -1.5
    x = np.array([x1, x2])
    z = np.dot(w, x) + b
    return step(z)

def test_perceptron_and():
    print("Part A — Perceptron (AND) truth table:")
    for x1, x2 in [(0,0),(0,1),(1,0),(1,1)]:
        print(f"{(x1,x2)} -> {perceptron_and(x1,x2)}")
    print()

# ---------------------------
# Part B: Feedforward NN (XOR) from scratch (NumPy)
# - network: 2 inputs -> 2 hidden (sigmoid) -> 1 output (sigmoid)
# - trained with simple gradient descent + MSE
# ---------------------------
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def sigmoid_deriv(s):
    return s * (1 - s)

class SmallFFNN:
    def __init__(self, n_input=2, n_hidden=2, n_output=1, seed=1):
        rng = np.random.RandomState(seed)
        # Xavier-ish init
        self.W1 = rng.uniform(-1,1,(n_input, n_hidden))
        self.b1 = np.zeros((1, n_hidden))
        self.W2 = rng.uniform(-1,1,(n_hidden, n_output))
        self.b2 = np.zeros((1, n_output))

    def forward(self, X):
        self.Z1 = np.dot(X, self.W1) + self.b1    # shape (m, n_hidden)
        self.A1 = sigmoid(self.Z1)                # hidden activations
        self.Z2 = np.dot(self.A1, self.W2) + self.b2
        self.A2 = sigmoid(self.Z2)                # output
        return self.A2

    def compute_loss(self, Y, Y_hat):
        # MSE
        return np.mean(0.5 * (Y - Y_hat)**2)

    def backward(self, X, Y, lr=0.5):
        m = X.shape[0]
        # output layer delta
        dZ2 = (self.A2 - Y) * sigmoid_deriv(self.A2)   # shape (m,1)
        dW2 = np.dot(self.A1.T, dZ2) / m
        db2 = np.sum(dZ2, axis=0, keepdims=True) / m
        # hidden layer
        dA1 = np.dot(dZ2, self.W2.T)
        dZ1 = dA1 * sigmoid_deriv(self.A1)
        dW1 = np.dot(X.T, dZ1) / m
        db1 = np.sum(dZ1, axis=0, keepdims=True) / m

        # gradient descent update
        self.W2 -= lr * dW2
        self.b2 -= lr * db2
        self.W1 -= lr * dW1
        self.b1 -= lr * db1

    def train(self, X, Y, epochs=10000, lr=0.5, print_every=2000):
        for i in range(1, epochs+1):
            y_hat = self.forward(X)
            loss = self.compute_loss(Y, y_hat)
            self.backward(X, Y, lr)
            if i % print_every == 0 or i==1:
                print(f"Epoch {i:5d} / {epochs}, loss = {loss:.6f}")
        return loss

def run_xor_from_scratch():
    # XOR dataset
    X = np.array([[0,0],[0,1],[1,0],[1,1]], dtype=float)
    Y = np.array([[0],[1],[1],[0]], dtype=float)

    model = SmallFFNN()
    print("Part B — Training small FFNN from scratch to learn XOR")
    model.train(X, Y, epochs=10000, lr=0.8, print_every=2000)
    preds = model.forward(X)
    print("Raw outputs (sigmoid):")
    print(np.round(preds, 4))
    binary_preds = (preds >= 0.5).astype(int)
    print("Binarized predictions:")
    print(binary_preds.reshape(-1))
    print("Expected:")
    print(Y.reshape(-1))
    print()

# ---------------------------
# Part C: Multilayer Perceptron (sklearn) on digits dataset
# ---------------------------
def run_sklearn_mlp_on_digits():
    print("Part C — MLP (scikit-learn) on digits dataset")
    digits = load_digits()
    X = digits.data
    y = digits.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # simple MLP; adjust hidden_layer_sizes as needed
    clf = MLPClassifier(hidden_layer_sizes=(64,32), activation='relu', solver='adam',
                        max_iter=300, random_state=42)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Test accuracy on digits dataset: {acc*100:.2f}%")
    print()

# ---------------------------
# Main: run all parts
# ---------------------------
if __name__ == "__main__":
    print("\n=== Experiment 02: Building Neural Networks from Scratch ===\n")
    # Part A
    test_perceptron_and()
    # Part B
    run_xor_from_scratch()
    # Part C
    run_sklearn_mlp_on_digits()

    
