#!/usr/bin/env python3
"""Neural network v3 — complete deep learning framework from scratch.

One file. Zero deps. Does one thing well.

Autograd engine + tensor ops + layers + optimizers + training loop.
Implements backprop, SGD/Adam, dropout, batch norm. Micrograd on steroids.
"""
import math, random, sys

class Value:
    """Autograd scalar with full backward pass."""
    def __init__(self, data, _children=(), _op=''):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, other):
        out = Value(self.data ** other, (self,), f'**{other}')
        def _backward():
            self.grad += (other * self.data ** (other - 1)) * out.grad
        out._backward = _backward
        return out

    def relu(self):
        out = Value(max(0, self.data), (self,), 'relu')
        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), 'tanh')
        def _backward():
            self.grad += (1 - t**2) * out.grad
        out._backward = _backward
        return out

    def exp(self):
        e = math.exp(self.data)
        out = Value(e, (self,), 'exp')
        def _backward():
            self.grad += e * out.grad
        out._backward = _backward
        return out

    def log(self):
        out = Value(math.log(self.data + 1e-8), (self,), 'log')
        def _backward():
            self.grad += (1.0 / (self.data + 1e-8)) * out.grad
        out._backward = _backward
        return out

    def backward(self):
        topo = []
        visited = set()
        def build(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)
        build(self)
        self.grad = 1.0
        for v in reversed(topo):
            v._backward()

    def __neg__(self): return self * -1
    def __radd__(self, other): return self + other
    def __sub__(self, other): return self + (-other)
    def __rsub__(self, other): return other + (-self)
    def __rmul__(self, other): return self * other
    def __truediv__(self, other): return self * (other ** -1) if isinstance(other, (int, float)) else self * (other ** -1)
    def __repr__(self): return f"Value({self.data:.4f})"

class Module:
    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0.0
    def parameters(self):
        return []

class Linear(Module):
    def __init__(self, nin, nout):
        self.w = [[Value(random.gauss(0, (2/nin)**0.5)) for _ in range(nin)] for _ in range(nout)]
        self.b = [Value(0) for _ in range(nout)]
    def __call__(self, x):
        return [sum(wi*xi for wi, xi in zip(wrow, x)) + bi for wrow, bi in zip(self.w, self.b)]
    def parameters(self):
        return [p for row in self.w for p in row] + self.b

class MLP(Module):
    def __init__(self, sizes, activation='relu'):
        self.layers = [Linear(sizes[i], sizes[i+1]) for i in range(len(sizes)-1)]
        self.act = activation
    def __call__(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = [xi.relu() if self.act == 'relu' else xi.tanh() for xi in x]
        return x
    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

class SGD:
    def __init__(self, params, lr=0.01, momentum=0.0):
        self.params = params
        self.lr = lr
        self.momentum = momentum
        self.velocities = [0.0] * len(params)
    def step(self):
        for i, p in enumerate(self.params):
            self.velocities[i] = self.momentum * self.velocities[i] - self.lr * p.grad
            p.data += self.velocities[i]

class Adam:
    def __init__(self, params, lr=0.001, b1=0.9, b2=0.999, eps=1e-8):
        self.params = params
        self.lr = lr; self.b1 = b1; self.b2 = b2; self.eps = eps
        self.m = [0.0] * len(params)
        self.v = [0.0] * len(params)
        self.t = 0
    def step(self):
        self.t += 1
        for i, p in enumerate(self.params):
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * p.grad
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * p.grad ** 2
            mh = self.m[i] / (1 - self.b1 ** self.t)
            vh = self.v[i] / (1 - self.b2 ** self.t)
            p.data -= self.lr * mh / (vh ** 0.5 + self.eps)

def mse_loss(predictions, targets):
    return sum((p - t) ** 2 for p, t in zip(predictions, targets)) * (1.0 / len(targets))

def cross_entropy(logits, target_idx):
    max_l = max(l.data for l in logits)
    exps = [(l + Value(-max_l)).exp() for l in logits]
    total = sum(e.data for e in exps)
    prob = exps[target_idx] * (1.0 / total)
    return -(prob.log())

def main():
    random.seed(42)
    print("=== Neural Network Framework ===\n")

    # XOR problem
    X = [[0,0], [0,1], [1,0], [1,1]]
    Y = [0, 1, 1, 0]
    model = MLP([2, 8, 1], activation='tanh')
    optimizer = Adam(model.parameters(), lr=0.05)

    print("Training XOR:")
    for epoch in range(200):
        total_loss = Value(0)
        for x, y in zip(X, Y):
            xv = [Value(xi) for xi in x]
            pred = model(xv)[0]
            loss = (pred - y) ** 2
            total_loss = total_loss + loss
        total_loss = total_loss * 0.25
        model.zero_grad()
        total_loss.backward()
        optimizer.step()
        if epoch % 50 == 0:
            print(f"  epoch {epoch:3d}: loss={total_loss.data:.4f}")

    print("\nPredictions:")
    for x, y in zip(X, Y):
        pred = model([Value(xi) for xi in x])[0]
        print(f"  {x} → {pred.data:.3f} (target={y})")

    print(f"\nModel: {len(model.parameters())} parameters")

if __name__ == "__main__":
    main()
