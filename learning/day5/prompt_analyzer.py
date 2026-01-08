"""
Day 5: Prompt Analyzer
Analyze prompts without making API calls

Mathematical Concepts:
- Token counting (approximate)
- Information density (entropy)
- Prompt efficiency metrics
"""

import re
from typing import Dict, List, Tuple
from collections import Counter


def estimate_tokens(text: str) -> int:
    """
    Estimate token count (rough approximation)
    
    Mathematical:
    - OpenAI uses BPE (Byte Pair Encoding)
    - Rough rule: 1 token ≈ 4 characters (English)
    - More accurate: Use tiktoken library (but requires API)
    
    Args:
        text: Text to count tokens for
    
    Returns:
        Estimated token count
    """
    # Simple approximation: 1 token ≈ 4 characters
    # This is a rough estimate - actual tokens vary
    return len(text) // 4


def count_words(text: str) -> int:
    """Count words in text"""
    return len(text.split())


def count_characters(text: str) -> int:
    """Count characters in text"""
    return len(text)


def analyze_prompt_structure(prompt: str) -> Dict:
    """
    Analyze prompt structure and patterns
    
    Returns:
        Dictionary with analysis metrics
    """
    # Basic metrics
    char_count = count_characters(prompt)
    word_count = count_words(prompt)
    token_estimate = estimate_tokens(prompt)
    
    # Structure analysis
    lines = prompt.split('\n')
    paragraphs = [p for p in prompt.split('\n\n') if p.strip()]
    
    # Count instructions vs examples
    instruction_keywords = ['must', 'should', 'always', 'never', 'ensure', 'create', 'generate']
    example_indicators = ['example', 'sample', 'here is', 'for instance']
    
    instruction_count = sum(1 for word in prompt.lower().split() if word in instruction_keywords)
    example_count = sum(1 for line in lines if any(indicator in line.lower() for indicator in example_indicators))
    
    # Repetition analysis (find repeated phrases)
    words = prompt.lower().split()
    word_freq = Counter(words)
    repeated_words = {word: count for word, count in word_freq.items() if count > 3 and len(word) > 3}
    
    return {
        "character_count": char_count,
        "word_count": word_count,
        "estimated_tokens": token_estimate,
        "line_count": len(lines),
        "paragraph_count": len(paragraphs),
        "instruction_keywords": instruction_count,
        "example_indicators": example_count,
        "repeated_words": dict(repeated_words),
        "average_line_length": char_count / len(lines) if lines else 0,
        "average_paragraph_length": char_count / len(paragraphs) if paragraphs else 0,
    }


def calculate_efficiency_metrics(prompt: str, quality_score: float = 1.0) -> Dict:
    """
    Calculate prompt efficiency metrics
    
    Mathematical:
    - Token Efficiency = Quality / Token Count
    - Information Density = Unique Information / Total Tokens
    - Redundancy = Repeated Content / Total Content
    
    Args:
        prompt: Prompt text
        quality_score: Quality score (0-1), default 1.0
    
    Returns:
        Dictionary with efficiency metrics
    """
    analysis = analyze_prompt_structure(prompt)
    
    token_count = analysis["estimated_tokens"]
    word_count = analysis["word_count"]
    
    # Calculate unique words (information content)
    unique_words = len(set(prompt.lower().split()))
    redundancy_ratio = 1 - (unique_words / word_count) if word_count > 0 else 0
    
    # Efficiency metrics
    token_efficiency = quality_score / token_count if token_count > 0 else 0
    information_density = unique_words / token_count if token_count > 0 else 0
    
    return {
        "token_efficiency": token_efficiency,
        "information_density": information_density,
        "redundancy_ratio": redundancy_ratio,
        "unique_words": unique_words,
        "total_words": word_count,
        "unique_to_total_ratio": unique_words / word_count if word_count > 0 else 0,
    }


def compare_prompts(prompt1: str, prompt2: str, name1: str = "Prompt 1", name2: str = "Prompt 2") -> Dict:
    """
    Compare two prompts side by side
    
    Useful for A/B testing prompt optimizations
    
    Args:
        prompt1: First prompt
        prompt2: Second prompt
        name1: Name for first prompt
        name2: Name for second prompt
    
    Returns:
        Comparison dictionary
    """
    analysis1 = analyze_prompt_structure(prompt1)
    analysis2 = analyze_prompt_structure(prompt2)
    
    efficiency1 = calculate_efficiency_metrics(prompt1)
    efficiency2 = calculate_efficiency_metrics(prompt2)
    
    # Calculate improvements
    token_reduction = ((analysis1["estimated_tokens"] - analysis2["estimated_tokens"]) / analysis1["estimated_tokens"]) * 100
    word_reduction = ((analysis1["word_count"] - analysis2["word_count"]) / analysis1["word_count"]) * 100
    
    return {
        name1: {
            "analysis": analysis1,
            "efficiency": efficiency1,
        },
        name2: {
            "analysis": analysis2,
            "efficiency": efficiency2,
        },
        "improvements": {
            "token_reduction_percent": token_reduction,
            "word_reduction_percent": word_reduction,
            "token_efficiency_change": efficiency2["token_efficiency"] - efficiency1["token_efficiency"],
            "information_density_change": efficiency2["information_density"] - efficiency1["information_density"],
        }
    }


def demonstrate_analysis():
    """
    Demonstrate prompt analysis
    """
    print("=" * 60)
    print("Prompt Analyzer - Understanding LLM Prompts")
    print("=" * 60)
    print()
    
    # Example prompts (before and after optimization)
    original_prompt = """
    You are an expert React component generator. You must create high-quality React components.
    You should always follow best practices. You must ensure components are accessible.
    You should create components that are reusable. You must ensure components follow React patterns.
    Always use TypeScript. Never use any. Always use proper types.
    Create components that are well-documented. Generate code that is production-ready.
    """
    
    optimized_prompt = """
    You are an expert React component generator. Create high-quality, accessible, reusable React components.
    Requirements:
    - Use TypeScript with proper types (no 'any')
    - Follow React best practices
    - Make components production-ready and well-documented
    """
    
    print("📊 Original Prompt Analysis:")
    print("-" * 60)
    original_analysis = analyze_prompt_structure(original_prompt)
    original_efficiency = calculate_efficiency_metrics(original_prompt)
    
    print(f"Characters: {original_analysis['character_count']}")
    print(f"Words: {original_analysis['word_count']}")
    print(f"Estimated Tokens: {original_analysis['estimated_tokens']}")
    print(f"Instruction Keywords: {original_analysis['instruction_keywords']}")
    print(f"Repeated Words: {original_analysis['repeated_words']}")
    print()
    print(f"Token Efficiency: {original_efficiency['token_efficiency']:.6f}")
    print(f"Information Density: {original_efficiency['information_density']:.2f}")
    print(f"Redundancy Ratio: {original_efficiency['redundancy_ratio']:.2%}")
    print()
    
    print("📊 Optimized Prompt Analysis:")
    print("-" * 60)
    optimized_analysis = analyze_prompt_structure(optimized_prompt)
    optimized_efficiency = calculate_efficiency_metrics(optimized_prompt)
    
    print(f"Characters: {optimized_analysis['character_count']}")
    print(f"Words: {optimized_analysis['word_count']}")
    print(f"Estimated Tokens: {optimized_analysis['estimated_tokens']}")
    print(f"Instruction Keywords: {optimized_analysis['instruction_keywords']}")
    print()
    print(f"Token Efficiency: {optimized_efficiency['token_efficiency']:.6f}")
    print(f"Information Density: {optimized_efficiency['information_density']:.2f}")
    print(f"Redundancy Ratio: {optimized_efficiency['redundancy_ratio']:.2%}")
    print()
    
    # Comparison
    print("📈 Comparison:")
    print("-" * 60)
    comparison = compare_prompts(original_prompt, optimized_prompt, "Original", "Optimized")
    improvements = comparison["improvements"]
    
    print(f"Token Reduction: {improvements['token_reduction_percent']:.1f}%")
    print(f"Word Reduction: {improvements['word_reduction_percent']:.1f}%")
    print(f"Token Efficiency Change: {improvements['token_efficiency_change']:.6f}")
    print(f"Information Density Change: {improvements['information_density_change']:.2f}")
    print()
    
    print("=" * 60)
    print("Key Takeaways:")
    print("=" * 60)
    print("1. Remove redundancy (repeated words/phrases)")
    print("2. Consolidate instructions (use lists)")
    print("3. Measure token efficiency (quality per token)")
    print("4. Optimize information density (unique info / tokens)")
    print("=" * 60)


if __name__ == "__main__":
    demonstrate_analysis()

