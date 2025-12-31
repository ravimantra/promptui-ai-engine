"""
Days 1-2: ML Fundamentals - Neural Network from Scratch
Build a simple neural network using only numpy to understand the math

Mathematical Concepts:
- Linear Algebra: Matrix multiplication, vectors
- Calculus: Derivatives, gradients, chain rule
- Backpropagation: How neural networks learn
"""

import numpy as np
from typing import List, Tuple


class SimpleNeuralNetwork:
    """
    Simple 2-layer neural network from scratch
    
    Mathematical Foundation:
    - Forward Pass: y = σ(W2 · σ(W1 · x + b1) + b2)
    - Where σ = sigmoid activation function
    - W1, W2 = weight matrices
    - b1, b2 = bias vectors
    """
    
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        """
        Initialize neural network with random weights
        
        Mathematical: Weight matrices initialized randomly
        - W1: input_size × hidden_size matrix
        - W2: hidden_size × output_size matrix
        """
        # Initialize weights randomly (small values)
        np.random.seed(42)  # For reproducibility
        
        # Layer 1 weights: input → hidden
        self.W1 = np.random.randn(input_size, hidden_size) * 0.1
        self.b1 = np.zeros((1, hidden_size))
        
        # Layer 2 weights: hidden → output
        self.W2 = np.random.randn(hidden_size, output_size) * 0.1
        self.b2 = np.zeros((1, output_size))
    
    def sigmoid(self, x: np.ndarray) -> np.ndarray:
        """
        Sigmoid activation function
        
        Mathematical: σ(x) = 1 / (1 + e^(-x))
        - Maps any value to range [0, 1]
        - Smooth, differentiable (important for backprop!)
        """
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))  # Clip to avoid overflow
    
    def sigmoid_derivative(self, x: np.ndarray) -> np.ndarray:
        """
        Derivative of sigmoid function
        
        Mathematical: σ'(x) = σ(x) × (1 - σ(x))
        - Needed for backpropagation (chain rule)
        """
        s = self.sigmoid(x)
        return s * (1 - s)
    
    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Forward pass through the network
        
        Mathematical Process:
        1. Layer 1: z1 = X · W1 + b1, a1 = σ(z1)
        2. Layer 2: z2 = a1 · W2 + b2, a2 = σ(z2)
        3. Return: output (a2) and intermediate values (for backprop)
        
        Args:
            X: Input matrix (batch_size × input_size)
        
        Returns:
            output: Network output (batch_size × output_size)
            z1, a1: Intermediate values (needed for backprop)
        """
        # Layer 1: Linear transformation + activation
        z1 = np.dot(X, self.W1) + self.b1  # Matrix multiplication: X · W1
        a1 = self.sigmoid(z1)  # Activation function
        
        # Layer 2: Linear transformation + activation
        z2 = np.dot(a1, self.W2) + self.b2  # Matrix multiplication: a1 · W2
        a2 = self.sigmoid(z2)  # Final output
        
        return a2, z1, a1
    
    def compute_loss(self, predictions: np.ndarray, targets: np.ndarray) -> float:
        """
        Mean Squared Error (MSE) loss function
        
        Mathematical: MSE = (1/n) × Σ(predicted - target)²
        - Measures how far predictions are from targets
        - Squared to penalize large errors more
        """
        m = targets.shape[0]  # Number of samples
        loss = np.mean((predictions - targets) ** 2)
        return loss
    
    def backward(
        self, 
        X: np.ndarray, 
        y: np.ndarray, 
        output: np.ndarray, 
        z1: np.ndarray, 
        a1: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Backpropagation algorithm
        
        Mathematical Process (Chain Rule):
        1. Compute output error: δ2 = (output - y) × σ'(z2)
        2. Compute hidden layer error: δ1 = (δ2 · W2^T) × σ'(z1)
        3. Compute gradients:
           - dW2 = a1^T · δ2
           - db2 = sum(δ2)
           - dW1 = X^T · δ1
           - db1 = sum(δ1)
        
        This is the CORE of neural network learning!
        """
        m = X.shape[0]  # Number of samples
        
        # Output layer error
        delta2 = (output - y) * self.sigmoid_derivative(
            np.dot(a1, self.W2) + self.b2
        )
        
        # Hidden layer error (backpropagate through weights)
        delta1 = np.dot(delta2, self.W2.T) * self.sigmoid_derivative(z1)
        
        # Compute gradients (partial derivatives)
        dW2 = np.dot(a1.T, delta2) / m
        db2 = np.sum(delta2, axis=0, keepdims=True) / m
        dW1 = np.dot(X.T, delta1) / m
        db1 = np.sum(delta1, axis=0, keepdims=True) / m
        
        return dW1, db1, dW2, db2
    
    def update_weights(
        self, 
        dW1: np.ndarray, 
        db1: np.ndarray, 
        dW2: np.ndarray, 
        db2: np.ndarray, 
        learning_rate: float = 0.1
    ):
        """
        Update weights using gradient descent
        
        Mathematical: W = W - α × ∇W
        - α (alpha) = learning rate
        - ∇W = gradient (partial derivative)
        - Move in direction opposite to gradient (minimize loss)
        """
        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1
        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2
    
    def train(
        self, 
        X: np.ndarray, 
        y: np.ndarray, 
        epochs: int = 1000, 
        learning_rate: float = 0.1
    ):
        """
        Training loop: Forward pass → Backward pass → Update weights
        
        Mathematical Process:
        1. Forward: Compute predictions
        2. Loss: Measure error
        3. Backward: Compute gradients
        4. Update: Adjust weights (gradient descent)
        5. Repeat until convergence
        """
        for epoch in range(epochs):
            # Forward pass
            output, z1, a1 = self.forward(X)
            
            # Compute loss
            loss = self.compute_loss(output, y)
            
            # Backward pass (backpropagation)
            dW1, db1, dW2, db2 = self.backward(X, y, output, z1, a1)
            
            # Update weights (gradient descent)
            self.update_weights(dW1, db1, dW2, db2, learning_rate)
            
            # Print progress every 100 epochs
            if epoch % 100 == 0:
                print(f"Epoch {epoch}, Loss: {loss:.4f}")
        
        return loss


# Example: Train on simple XOR problem
if __name__ == "__main__":
    print("=" * 60)
    print("Neural Network from Scratch - Learning Days 1-2")
    print("=" * 60)
    print()
    
    # XOR problem: Classic test for neural networks
    # Input: [0,0] → Output: 0
    # Input: [0,1] → Output: 1
    # Input: [1,0] → Output: 1
    # Input: [1,1] → Output: 0
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([[0], [1], [1], [0]])
    
    print("Training Data (XOR Problem):")
    print("Input | Output")
    print("------|-------")
    for i in range(len(X)):
        print(f"{X[i]} | {y[i][0]}")
    print()
    
    # Create and train network
    nn = SimpleNeuralNetwork(input_size=2, hidden_size=4, output_size=1)
    
    print("Training Neural Network...")
    print("-" * 60)
    final_loss = nn.train(X, y, epochs=1000, learning_rate=0.5)
    print()
    
    # Test the trained network
    print("Testing Trained Network:")
    print("-" * 60)
    predictions, _, _ = nn.forward(X)
    
    print("Input | Expected | Predicted | Error")
    print("------|----------|----------|------")
    for i in range(len(X)):
        expected = y[i][0]
        predicted = predictions[i][0]
        error = abs(expected - predicted)
        print(f"{X[i]} | {expected:8.1f} | {predicted:8.4f} | {error:.4f}")
    
    print()
    print("=" * 60)
    print("✅ Neural Network Training Complete!")
    print("=" * 60)
    print()
    print("What you learned:")
    print("1. Matrix multiplication (forward pass)")
    print("2. Loss function (MSE)")
    print("3. Backpropagation (chain rule)")
    print("4. Gradient descent (weight updates)")
    print()
    print("This is how embeddings work mathematically!")
    print("Embeddings = learned vector representations from neural networks")

