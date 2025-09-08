# train_word_connotation.py
import csv
import math
import json
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter

DATA_PATH = "word_connotation_dataset.csv"
MODEL_PATH = "word_connotation_model.npz"
VAL_SPLIT = 0.2
HIDDEN = 32
EPOCHS = 120
LR = 0.03
BATCH_SIZE = 32
WEIGHT_DECAY = 1e-4
SEED = 42

random.seed(SEED)
np.random.seed(SEED)

alphabet = [chr(i) for i in range(ord('a'), ord('z') + 1)]

def featurize_word(word: str) -> np.ndarray:
    w = word.lower()
    cnt = Counter([c for c in w if 'a' <= c <= 'z'])
    vec = [cnt.get(c, 0) for c in alphabet]
    vec.append(len(w))
    vec.append(w.count("_"))
    return np.array(vec, dtype=np.float32)

def one_hot(y, num_classes=2):
    oh = np.zeros((y.shape[0], num_classes), dtype=np.float32)
    oh[np.arange(y.shape[0]), y] = 1.0
    return oh

class MLP:
    def __init__(self, input_dim, hidden_dim, output_dim=2, seed=123):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 0.05, size=(input_dim, hidden_dim)).astype(np.float32)
        self.b1 = np.zeros((1, hidden_dim), dtype=np.float32)
        self.W2 = rng.normal(0, 0.05, size=(hidden_dim, output_dim)).astype(np.float32)
        self.b2 = np.zeros((1, output_dim), dtype=np.float32)

    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.h1 = np.maximum(self.z1, 0)  # ReLU
        self.z2 = self.h1 @ self.W2 + self.b2
        z2_shift = self.z2 - np.max(self.z2, axis=1, keepdims=True)
        exp = np.exp(z2_shift)
        self.probs = exp / np.sum(exp, axis=1, keepdims=True)
        return self.probs

    def compute_loss(self, y_true):
        y_oh = one_hot(y_true, num_classes=2)
        eps = 1e-9
        logp = -np.log(self.probs + eps)
        return np.mean(np.sum(y_oh * logp, axis=1))

    def backward(self, X, y_true, lr=1e-2, weight_decay=1e-4):
        y_oh = one_hot(y_true, num_classes=2)
        dz2 = (self.probs - y_oh) / X.shape[0]
        dW2 = self.h1.T @ dz2 + weight_decay * self.W2
        db2 = np.sum(dz2, axis=0, keepdims=True)
        dh1 = dz2 @ self.W2.T
        dz1 = dh1 * (self.z1 > 0)
        dW1 = X.T @ dz1 + weight_decay * self.W1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        self.W1 -= lr * dW1
        self.b1 -= lr * db1
        self.W2 -= lr * dW2
        self.b2 -= lr * db2

def accuracy(model, X, y):
    probs = model.forward(X)
    preds = np.argmax(probs, axis=1)
    return np.mean(preds == y)

def load_data(path):
    df = pd.read_csv(path)
    X = np.vstack([featurize_word(w) for w in df["word"].tolist()])
    y = (df["label"].astype(str).str.lower() == "good").astype(int).values
    return X, y

def main():
    X, y = load_data(DATA_PATH)
    idx = np.arange(len(X))
    np.random.shuffle(idx)
    split = int((1.0 - VAL_SPLIT) * len(X))
    train_idx, val_idx = idx[:split], idx[split:]
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    model = MLP(input_dim=X.shape[1], hidden_dim=HIDDEN, output_dim=2)

    # live plots
    plt.ion()
    fig1, ax1 = plt.subplots()
    fig2, ax2 = plt.subplots()
    train_acc_hist, val_acc_hist, loss_hist = [], [], []

    for epoch in range(1, EPOCHS + 1):
        perm = np.random.permutation(len(X_train))
        for i in range(0, len(X_train), BATCH_SIZE):
            batch = perm[i:i+BATCH_SIZE]
            Xb, yb = X_train[batch], y_train[batch]
            model.forward(Xb)
            _ = model.compute_loss(yb)
            model.backward(Xb, yb, lr=LR, weight_decay=WEIGHT_DECAY)

        tr_acc = accuracy(model, X_train, y_train)
        va_acc = accuracy(model, X_val, y_val)
        model.forward(X_train)
        tr_loss = model.compute_loss(y_train)

        train_acc_hist.append(tr_acc)
        val_acc_hist.append(va_acc)
        loss_hist.append(tr_loss)

        # update accuracy plot
        ax1.clear()
        ax1.plot(range(1, len(train_acc_hist)+1), train_acc_hist, label="train_acc")
        ax1.plot(range(1, len(val_acc_hist)+1), val_acc_hist, label="val_acc")
        ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy"); ax1.set_title("Accuracy over Epochs")
        ax1.legend()
        fig1.canvas.draw(); fig1.canvas.flush_events()

        # update loss plot
        ax2.clear()
        ax2.plot(range(1, len(loss_hist)+1), loss_hist, label="loss")
        ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss"); ax2.set_title("Training Loss over Epochs")
        ax2.legend()
        fig2.canvas.draw(); fig2.canvas.flush_events()

        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d} | train_acc={tr_acc:.3f} val_acc={va_acc:.3f} loss={tr_loss:.3f}")

    # save model
    np.savez(
        MODEL_PATH,
        W1=model.W1, b1=model.b1, W2=model.W2, b2=model.b2,
        alphabet=np.array(alphabet), feature_count=X.shape[1]
    )
    print(f"\nSaved model to {MODEL_PATH}")

    # keep plots open at the end
    plt.ioff()
    plt.show()

if __name__ == "__main__":
    main()
