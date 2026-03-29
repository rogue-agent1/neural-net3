import argparse, random, math, json

def sigmoid(x): return 1/(1+math.exp(-max(-500, min(500, x))))
def sigmoid_d(x): s = sigmoid(x); return s*(1-s)
def relu(x): return max(0, x)
def relu_d(x): return 1 if x > 0 else 0

class NeuralNet:
    def __init__(self, layers, lr=0.1, seed=None):
        if seed: random.seed(seed)
        self.lr = lr
        self.weights = []
        self.biases = []
        for i in range(len(layers)-1):
            w = [[random.gauss(0, 0.5) for _ in range(layers[i])] for _ in range(layers[i+1])]
            b = [0.0] * layers[i+1]
            self.weights.append(w)
            self.biases.append(b)

    def forward(self, x):
        self.activations = [x]
        self.zs = []
        for w, b in zip(self.weights, self.biases):
            z = [sum(w[j][k]*x[k] for k in range(len(x))) + b[j] for j in range(len(w))]
            self.zs.append(z)
            x = [sigmoid(v) for v in z]
            self.activations.append(x)
        return x

    def backward(self, target):
        deltas = [None] * len(self.weights)
        output = self.activations[-1]
        error = [output[j] - target[j] for j in range(len(target))]
        deltas[-1] = [error[j] * sigmoid_d(self.zs[-1][j]) for j in range(len(error))]
        for l in range(len(self.weights)-2, -1, -1):
            d = []
            for j in range(len(self.weights[l])):
                e = sum(self.weights[l+1][k][j] * deltas[l+1][k] for k in range(len(deltas[l+1])))
                d.append(e * sigmoid_d(self.zs[l][j]))
            deltas[l] = d
        for l in range(len(self.weights)):
            for j in range(len(self.weights[l])):
                for k in range(len(self.weights[l][j])):
                    self.weights[l][j][k] -= self.lr * deltas[l][j] * self.activations[l][k]
                self.biases[l][j] -= self.lr * deltas[l][j]

    def train(self, data, epochs):
        for ep in range(epochs):
            loss = 0
            for x, t in data:
                out = self.forward(x)
                loss += sum((out[j]-t[j])**2 for j in range(len(t)))
                self.backward(t)
            if ep % (epochs//5) == 0: print(f"Epoch {ep:5d} loss={loss/len(data):.6f}")

def main():
    p = argparse.ArgumentParser(description="Neural network")
    p.add_argument("--xor", action="store_true")
    p.add_argument("--layers", nargs="+", type=int)
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--lr", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.xor:
        data = [([0,0],[0]), ([0,1],[1]), ([1,0],[1]), ([1,1],[0])]
        nn = NeuralNet([2,4,1], args.lr, args.seed)
        nn.train(data, args.epochs)
        print("Results:")
        for x, t in data:
            print(f"  {x} -> {nn.forward(x)[0]:.4f} (expected {t[0]})")
    else:
        p.print_help()

if __name__ == "__main__":
    main()
