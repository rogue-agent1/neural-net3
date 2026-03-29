#!/usr/bin/env python3
"""Multi-layer neural network with backpropagation."""
import sys, math, random

def sigmoid(x): return 1/(1+math.exp(-max(-500,min(500,x))))
def sigmoid_d(x): s = sigmoid(x); return s*(1-s)
def relu(x): return max(0, x)
def relu_d(x): return 1.0 if x > 0 else 0.0

class NeuralNet:
    def __init__(self, layers):
        self.layers = layers; self.weights = []; self.biases = []
        for i in range(len(layers)-1):
            scale = math.sqrt(2.0/layers[i])
            self.weights.append([[random.gauss(0,scale) for _ in range(layers[i])] for _ in range(layers[i+1])])
            self.biases.append([0.0]*layers[i+1])
    def forward(self, x):
        self.activations = [x]; self.zs = []
        for i in range(len(self.weights)):
            z = [sum(self.weights[i][j][k]*x[k] for k in range(len(x)))+self.biases[i][j] for j in range(len(self.weights[i]))]
            self.zs.append(z)
            x = [sigmoid(v) for v in z]; self.activations.append(x)
        return x
    def backward(self, target, lr=0.1):
        deltas = [None]*len(self.weights)
        output = self.activations[-1]
        deltas[-1] = [(output[j]-target[j])*sigmoid_d(self.zs[-1][j]) for j in range(len(output))]
        for l in range(len(self.weights)-2, -1, -1):
            deltas[l] = [sum(deltas[l+1][j]*self.weights[l+1][j][i] for j in range(len(deltas[l+1])))*sigmoid_d(self.zs[l][i]) for i in range(len(self.zs[l]))]
        for l in range(len(self.weights)):
            for j in range(len(self.weights[l])):
                for k in range(len(self.weights[l][j])):
                    self.weights[l][j][k] -= lr * deltas[l][j] * self.activations[l][k]
                self.biases[l][j] -= lr * deltas[l][j]
    def train(self, X, y, epochs=100, lr=0.5):
        for _ in range(epochs):
            for xi, yi in zip(X, y): self.forward(xi); self.backward(yi, lr)

def main():
    random.seed(42)
    nn = NeuralNet([2, 4, 1])
    X = [[0,0],[0,1],[1,0],[1,1]]; y = [[0],[1],[1],[0]]  # XOR
    nn.train(X, y, epochs=5000, lr=1.0)
    for xi in X:
        out = nn.forward(xi)
        print(f"  {xi} -> {out[0]:.4f} ({'1' if out[0]>0.5 else '0'})")

if __name__ == "__main__": main()
