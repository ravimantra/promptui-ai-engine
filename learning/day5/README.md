# Day 5: LLM Usage Patterns & Prompting

## 🎯 Goal
Understand how LLMs work mathematically, optimize prompts, and improve your current prompt engineering

## 📚 Learning Materials (In Order)

### 1. Prompt Engineering Guide (OpenAI)
**Why:** Official best practices
- Read: https://platform.openai.com/docs/guides/prompt-engineering
- Focus: System prompts, few-shot learning, chain-of-thought
- Time: 1-2 hours

### 2. LLM Math: Token Probabilities
**Why:** Understand how LLMs generate text
- Read: https://lilianweng.github.io/posts/2021-07-11-diffusion-models/
- Focus: Token probability distributions, sampling strategies
- Time: 1-2 hours

### 3. Temperature & Sampling Explained
**Why:** Control LLM creativity/consistency
- Read: https://www.anthropic.com/research/understanding-temperature
- Understand: Temperature, top-k, top-p sampling
- Time: 1 hour

### 4. Token Counting & Optimization
**Why:** Reduce costs, improve speed
- Read: https://platform.openai.com/tokenizer
- Try: Token counter tools
- Time: 30 minutes

**Total Time: 3.5-5.5 hours**

## 🧮 Mathematical Concepts to Master

### Token Probability Distributions
- **Probability**: P(token | context) = softmax(logits)
- **Logits**: Raw scores from neural network
- **Softmax**: Converts logits to probabilities

### Temperature Sampling
```
P(token) = exp(logit / temperature) / Σ exp(logit_i / temperature)
```
- **Temperature = 0**: Deterministic (always pick highest probability)
- **Temperature = 1**: Use raw probabilities
- **Temperature > 1**: More random/creative
- **Your current**: Temperature = 0.7 (balanced)

### Top-k & Top-p Sampling
- **Top-k**: Sample from k most likely tokens
- **Top-p (nucleus)**: Sample from tokens with cumulative probability ≤ p
- **Purpose**: Control diversity vs quality

### Information Theory
- **Entropy**: Measure of uncertainty H(X) = -Σ P(x) log P(x)
- **Mutual Information**: I(X;Y) = H(X) - H(X|Y)
- **Token Efficiency**: Information / Token Count

## 💻 Hands-On Project

**What you'll build:**
1. Prompt analyzer (count tokens, measure efficiency)
2. Prompt optimizer (remove redundancy, compress)
3. Temperature/sampling tester (understand effects)

**Files:**
- `learning/day5/prompt_analyzer.py` - Analyze current prompts
- `learning/day5/prompt_optimizer.py` - Optimize prompts
- `learning/day5/sampling_demo.py` - Understand sampling

## 🎨 Product Integration

**Current System:**
```typescript
// apps/web/src/app/api/chat/route.ts
temperature: 0.7,
max_tokens: 2000,
model: 'gpt-4o-mini'
```

**Analysis Tasks:**
1. Analyze current system prompts (token count, efficiency)
2. Optimize prompts (reduce tokens, maintain quality)
3. Test different temperatures (find optimal)
4. Document prompt patterns

## ✅ Day 5 Checklist

- [ ] Read OpenAI prompt engineering guide
- [ ] Understand token probability distributions
- [ ] Learn temperature & sampling strategies
- [ ] Analyze current system prompts
- [ ] Build prompt analyzer tool
- [ ] Optimize at least one prompt
- [ ] Document findings

## 🚀 Next Steps

After Day 5, you'll understand:
- How LLMs generate text (mathematically)
- How to optimize prompts (reduce costs)
- How temperature affects output
- Best practices for prompt engineering

Then move to Days 6-7: RAG Fundamentals

