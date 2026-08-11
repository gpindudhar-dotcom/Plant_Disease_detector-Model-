import numpy as np


# ---------------------------------------------------------
# Activation Functions
# ---------------------------------------------------------

def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))


def relu(x):
    return np.maximum(0, x)


def tanh(x):
    return np.tanh(x)


# ---------------------------------------------------------
# Derivatives
# ---------------------------------------------------------

def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)


def relu_derivative(x):
    return (x > 0).astype(float)


# ---------------------------------------------------------
# Perceptron
# ---------------------------------------------------------

class SimplePerceptron:

    def __init__(self, learning_rate=0.1, epochs=100):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = 0

    def fit(self, X, y):

        self.weights = np.zeros(X.shape[1])

        for _ in range(self.epochs):

            for xi, target in zip(X, y):

                linear_output = np.dot(xi, self.weights) + self.bias

                prediction = 1 if linear_output >= 0 else 0

                error = target - prediction

                self.weights += self.learning_rate * error * xi

                self.bias += self.learning_rate * error

        return self

    def predict(self, X):

        linear_output = np.dot(X, self.weights) + self.bias

        return (linear_output >= 0).astype(int)


# ---------------------------------------------------------
# Neural Network Concepts
# ---------------------------------------------------------

def explain_forward_propagation():

    return """
Forward Propagation:

Input Layer
     ↓
Weighted Sum
     ↓
Activation Function
     ↓
Hidden Layer
     ↓
Weighted Sum
     ↓
Output Layer
     ↓
Prediction
"""


def explain_backward_propagation():

    return """
Backward Propagation:

Prediction
     ↓
Calculate Loss
     ↓
Calculate Gradients
     ↓
Propagate Error Backward
     ↓
Update Weights
     ↓
Repeat
"""


def neural_network_summary():

    return {
        "Perceptron":
            "A basic artificial neuron used for binary classification.",

        "MLP":
            "A Multilayer Perceptron contains input, hidden and output layers.",

        "Activation":
            "Activation functions introduce non-linearity into neural networks.",

        "Forward Propagation":
            "Inputs pass through the network to generate a prediction.",

        "Backward Propagation":
            "The error is propagated backward to calculate gradients.",

        "Loss Function":
            "Measures the difference between predicted and actual values.",

        "Optimizer":
            "Updates model parameters to minimize the loss."
    }