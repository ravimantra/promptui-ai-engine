# Days 1-2: ML + DL Core (Fast Track)

## 🎯 Goal
Understand mathematical foundations: Linear Algebra, Calculus, Statistics, Backpropagation

## 📚 Learning Materials (In Order)

### 1. StatQuest - ML Fundamentals (Start Here!)
**Why:** Visual, intuitive explanations. Perfect for building intuition.
- Watch: https://www.youtube.com/@statquest/playlists
- Focus on: "Machine Learning", "Neural Networks" playlists
- Time: 2-3 hours

### 2. scikit-learn User Guide
**Why:** Practical Python implementation
- Read: https://scikit-learn.org/stable/user_guide.html
- Focus on: Supervised learning basics
- Time: 1-2 hours

### 3. An Introduction to Statistical Learning (Free Book)
**Why:** Mathematical foundation
- Read: https://www.statlearning.com/
- Focus on: Chapter 2 (Statistical Learning), Chapter 3 (Linear Regression)
- Time: 2-3 hours

### 4. Neural Networks & Backprop (CS231n Notes)
**Why:** Deep understanding of neural networks
- Read: https://cs231n.github.io/neural-networks-1/
- Focus on: Forward pass, backpropagation math
- Time: 2-3 hours

**Total Time: 7-11 hours (spread over 2 days)**

## 🧮 Mathematical Concepts to Master

### Linear Algebra
- Vectors: What are they? How to add/multiply?
- Matrices: Matrix multiplication, transpose
- Dot Product: `A·B = Σ(Ai × Bi)`

### Calculus
- Derivatives: Rate of change
- Gradients: Direction of steepest ascent
- Chain Rule: How to compute derivatives of compositions

### Statistics
- Probability Distributions: Normal, uniform
- Maximum Likelihood: Finding best parameters

### Backpropagation
- Forward Pass: Compute output
- Backward Pass: Compute gradients
- Gradient Descent: Update weights

## 💻 Hands-On Project

Build: Simple Neural Network from Scratch (numpy only)

File: `ml_fundamentals.py`

**What you'll build:**
1. Neural network class (forward pass)
2. Loss function (mean squared error)
3. Backpropagation algorithm
4. Training loop (gradient descent)

**Why:** This teaches you how embeddings work mathematically!

## 🎨 Product Integration

**Task:** Analyze current keyword scoring mathematically

**Current System:**
```typescript
// packages/core/src/ai/exampleRetrieval/table.ts
score += 10;  // Exact match
score += 8;   // Intent match
score += 5;   // Explanation match
```

**Mathematical Analysis:**
- This is a **linear combination**: `score = w1×match1 + w2×match2 + w3×match3`
- Weights: `w1=10, w2=8, w3=5`
- This is **linear algebra** in action!

**Document:** Why keyword matching works (it's a weighted sum = linear algebra)

## ✅ Day 1 Checklist

- [ ] Watch StatQuest ML fundamentals (2-3 hours)
- [ ] Understand vectors and matrices
- [ ] Start building neural network from scratch
- [ ] Analyze keyword scoring as linear algebra

## ✅ Day 2 Checklist

- [ ] Read CS231n notes on backpropagation
- [ ] Complete neural network implementation
- [ ] Understand gradient descent
- [ ] Document mathematical foundation of current system

## 🚀 Next Steps

After Days 1-2, you'll understand:
- How neural networks work (mathematically)
- How embeddings are created (vector representations)
- Why your current scoring works (linear algebra)
- How to improve it (vector space model)

Then move to Days 3-4: Transformers & Embeddings

