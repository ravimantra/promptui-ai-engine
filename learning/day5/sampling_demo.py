"""
Day 5: Sampling Demo - Understanding Temperature & Sampling

Mathematical Concepts:
- Temperature: Controls randomness in token selection
- Top-k: Sample from k most likely tokens
- Top-p (nucleus): Sample from tokens with cumulative probability ≤ p
"""

import numpy as np
from typing import List, Tuple


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """
    Apply softmax with temperature
    
    Mathematical:
    P(token_i) = exp(logit_i / T) / Σ exp(logit_j / T)
    
    Where:
    - T = temperature
    - T = 0: Deterministic (always pick highest)
    - T = 1: Use raw probabilities
    - T > 1: More random/creative
    
    Args:
        logits: Raw scores from model
        temperature: Temperature parameter
    
    Returns:
        Probability distribution
    """
    # Scale by temperature
    scaled_logits = logits / temperature
    
    # Subtract max for numerical stability
    scaled_logits = scaled_logits - np.max(scaled_logits)
    
    # Compute softmax
    exp_logits = np.exp(scaled_logits)
    probabilities = exp_logits / np.sum(exp_logits)
    
    return probabilities


def sample_top_k(probabilities: np.ndarray, k: int) -> np.ndarray:
    """
    Top-k sampling: Only consider k most likely tokens
    
    Mathematical:
    1. Sort probabilities
    2. Take top k
    3. Renormalize
    4. Sample from this subset
    
    Args:
        probabilities: Probability distribution
        k: Number of top tokens to consider
    
    Returns:
        Modified probability distribution (only top-k)
    """
    # Get indices of top k
    top_k_indices = np.argsort(probabilities)[-k:]
    
    # Create new distribution (zeros except top-k)
    top_k_probs = np.zeros_like(probabilities)
    top_k_probs[top_k_indices] = probabilities[top_k_indices]
    
    # Renormalize
    top_k_probs = top_k_probs / np.sum(top_k_probs)
    
    return top_k_probs


def sample_top_p(probabilities: np.ndarray, p: float) -> np.ndarray:
    """
    Top-p (nucleus) sampling: Sample from tokens with cumulative probability ≤ p
    
    Mathematical:
    1. Sort probabilities (descending)
    2. Take tokens until cumulative probability ≤ p
    3. Renormalize
    4. Sample from this subset
    
    Args:
        probabilities: Probability distribution
        p: Cumulative probability threshold (0-1)
    
    Returns:
        Modified probability distribution (nucleus)
    """
    # Sort probabilities (descending)
    sorted_indices = np.argsort(probabilities)[::-1]
    sorted_probs = probabilities[sorted_indices]
    
    # Calculate cumulative probabilities
    cumulative = np.cumsum(sorted_probs)
    
    # Find cutoff (where cumulative > p)
    cutoff_idx = np.searchsorted(cumulative, p) + 1
    
    # Create new distribution
    nucleus_probs = np.zeros_like(probabilities)
    nucleus_indices = sorted_indices[:cutoff_idx]
    nucleus_probs[nucleus_indices] = probabilities[nucleus_indices]
    
    # Renormalize
    nucleus_probs = nucleus_probs / np.sum(nucleus_probs)
    
    return nucleus_probs


def demonstrate_sampling():
    """
    Demonstrate different sampling strategies
    """
    print("=" * 60)
    print("Sampling Strategies - Temperature, Top-k, Top-p")
    print("=" * 60)
    print()
    
    # Simulated logits (raw scores from model)
    # Higher logit = more likely token
    logits = np.array([2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0])
    token_names = ['table', 'modal', 'input', 'button', 'card', 'badge', 'divider']
    
    print("📊 Original Logits (Raw Scores):")
    print("-" * 60)
    for token, logit in zip(token_names, logits):
        print(f"  {token:10s}: {logit:6.2f}")
    print()
    
    # Different temperatures
    print("🌡️  Temperature Effects:")
    print("-" * 60)
    
    temperatures = [0.0, 0.5, 1.0, 1.5, 2.0]
    
    for temp in temperatures:
        probs = softmax(logits, temperature=temp)
        max_idx = np.argmax(probs)
        
        print(f"\nTemperature = {temp:.1f}:")
        print(f"  Most likely: {token_names[max_idx]} ({probs[max_idx]:.2%})")
        print(f"  Distribution: ", end="")
        for token, prob in zip(token_names, probs):
            if prob > 0.01:  # Only show significant probabilities
                print(f"{token}({prob:.1%}) ", end="")
        print()
    
    print()
    
    # Top-k sampling
    print("🔝 Top-k Sampling:")
    print("-" * 60)
    
    base_probs = softmax(logits, temperature=1.0)
    
    for k in [1, 3, 5]:
        top_k_probs = sample_top_k(base_probs, k)
        max_idx = np.argmax(top_k_probs)
        
        print(f"\nTop-{k}:")
        print(f"  Most likely: {token_names[max_idx]} ({top_k_probs[max_idx]:.2%})")
        print(f"  Considered tokens: ", end="")
        for i, (token, prob) in enumerate(zip(token_names, top_k_probs)):
            if prob > 0:
                print(f"{token}({prob:.1%}) ", end="")
        print()
    
    print()
    
    # Top-p (nucleus) sampling
    print("🎯 Top-p (Nucleus) Sampling:")
    print("-" * 60)
    
    for p in [0.5, 0.7, 0.9]:
        top_p_probs = sample_top_p(base_probs, p)
        max_idx = np.argmax(top_p_probs)
        
        print(f"\nTop-p = {p:.1f}:")
        print(f"  Most likely: {token_names[max_idx]} ({top_p_probs[max_idx]:.2%})")
        print(f"  Considered tokens: ", end="")
        for i, (token, prob) in enumerate(zip(token_names, top_p_probs)):
            if prob > 0:
                print(f"{token}({prob:.1%}) ", end="")
        print()
    
    print()
    print("=" * 60)
    print("Key Takeaways:")
    print("=" * 60)
    print("1. Temperature = 0: Deterministic (always same output)")
    print("2. Temperature = 1: Balanced (your current: 0.7)")
    print("3. Temperature > 1: More creative/random")
    print("4. Top-k: Limits diversity (only k options)")
    print("5. Top-p: Adaptive diversity (based on probability mass)")
    print("6. Your config: temperature=0.7 (good balance)")
    print("=" * 60)


if __name__ == "__main__":
    demonstrate_sampling()

