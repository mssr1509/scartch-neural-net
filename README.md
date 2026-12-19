# scratch-neural-nets
A lightweight, educational implementation of a 2-layer Neural Network built completely from scratch using NumPy to solve the non-linear XOR logic gate problem, without relying on heavy deep learning frameworks like TensorFlow or PyTorch.
---
Overview
This repository demonstrates the fundamental mathematics and architecture of Artificial Neural Networks (ANNs), covering:
Forward Propagation: Matrix dot products and activation functions.
Activation Function: Sigmoid activation ($f(x) = rac{1}{1 + e^{-x}}$) and its derivative.
Backpropagation: Gradient computation and weight/bias updates via the chain rule.
Loss Calculation: Binary cross-entropy loss tracking across training epochs.
---
Architecture
Input Layer: 2 input features (representing XOR binary inputs $A$ and $B$).
Hidden Layer: 2 neurons utilizing the Sigmoid activation function.
Output Layer: 1 neuron predicting the binary XOR output.
---
Code Implementation
import numpy as np
import matplotlib.pyplot as plt
# 1. Define XOR dataset
a = np.array([0, 0, 1, 1])
b = np.array([0, 1, 0, 1])
total_input = np.array([a, b])
y_xor = np.array([[0, 1, 1, 0]])
# 2. Sigmoid activation function
def sigmoid(x):
    return 1 / (1 + np.exp(-x))
# 3. Hyperparameters & Initialization
input_neurons, hidden_neurons, output_neurons = 2, 2, 1
samples = total_input.shape[1]
lr = 0.1
np.random.seed(42)
w1 = np.random.rand(hidden_neurons, input_neurons)
w2 = np.random.rand(output_neurons, hidden_neurons)
# 4. Forward Propagation
def forward_prop(w1, w2, x):
    z1 = np.dot(w1, x)
    a1 = sigmoid(z1)
    z2 = np.dot(w2, a1)
    a2 = sigmoid(z2)
    return z1, a1, z2, a2
# 5. Backward Propagation
def back_prop(m, w1, w2, z1, a1, z2, a2, y):
    dz2 = a2 - y
    dw2 = np.dot(dz2, a1.T) / m
    dz1 = np.dot(w2.T, dz2) * a1 * (1 - a1)
    dw1 = np.dot(dz1, total_input.T) / m
    dw1 = np.reshape(dw1, w1.shape)
    dw2 = np.reshape(dw2, w2.shape)
    return dz2, dw2, dz1, dw1
# 6. Training Loop
losses = []
iterations = 10000
for i in range(iterations):
    z1, a1, z2, a2 = forward_prop(w1, w2, total_input)
    loss = -(1 / samples) * np.sum(y_xor * np.log(a2) + (1 - y_xor) * np.log(1 - a2))
    losses.append(loss)
    da2, dw2, dz1, dw1 = back_prop(samples, w1, w2, z1, a1, z2, a2, y_xor)
    w2 = w2 - lr * dw2
    w1 = w1 - lr * dw1
# 7. Prediction Function
def predict(w1, w2, test_input):
    _, _, _, a2 = forward_prop(w1, w2, test_input)
    pred = np.squeeze(a2)
    return 1 if pred >= 0.5 else 0
for val in [[0, 0], [0, 1], [1, 0], [1, 1]]:
    test_arr = np.array([[val[0]], [val[1]]])
    print(f"Input: {val} -> Output: {predict(w1, w2, test_arr)}")
---
Results
Input: [0, 0] -> Output: 0
Input: [0, 1] -> Output: 1
Input: [1, 0] -> Output: 1
Input: [1, 1] -> Output: 0
