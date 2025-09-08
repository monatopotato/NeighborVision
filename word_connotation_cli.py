# word_connotation_cli.py
#!/usr/bin/env python3
import sys
import numpy as np

MODEL_PATH = "word_connotation_model.npz"
alphabet = [chr(i) for i in range(ord('a'), ord('z')+1)]

def featurize_word(word: str) -> np.ndarray:
    w = word.lower()
    vec = [sum(1 for c in w if c == ch) for ch in alphabet]
    vec.append(len(w))
    vec.append(w.count("_"))
    return np.array(vec, dtype=np.float32)

class MLP:
    def __init__(self, params):
        self.W1 = params["W1"]; self.b1 = params["b1"]
        self.W2 = params["W2"]; self.b2 = params["b2"]

    def forward(self, X):
        z1 = X @ self.W1 + self.b1
        h1 = np.maximum(z1, 0)
        z2 = h1 @ self.W2 + self.b2
        z2_shift = z2 - np.max(z2, axis=1, keepdims=True)
        exp = np.exp(z2_shift)
        return exp / np.sum(exp, axis=1, keepdims=True)

def predict(mlp, word: str):
    x = featurize_word(word)[None, :]
    probs = mlp.forward(x)[0]
    idx = int(np.argmax(probs))
    label = "good" if idx == 1 else "bad"
    return label, float(probs[idx])

def main():
    try:
        params = np.load(MODEL_PATH)
    except Exception as e:
        print("Could not load model:", e)
        print("Train first with train_word_connotation.py")
        sys.exit(1)

    mlp = MLP(params)

    if len(sys.argv) > 1:
        for w in sys.argv[1:]:
            label, conf = predict(mlp, w)
            print(f"{w}: {label} (confidence={conf:.3f})")
    else:
        print("Type a word and press Enter (Ctrl+C to quit):")
        while True:
            try:
                w = input("> ").strip()
                if not w:
                    continue
                label, conf = predict(mlp, w)
                print(f"{w}: {label} (confidence={conf:.3f})")
            except (EOFError, KeyboardInterrupt):
                print("\nBye!")
                break

if __name__ == "__main__":
    main()
