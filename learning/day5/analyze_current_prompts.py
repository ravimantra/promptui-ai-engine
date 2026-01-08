"""
Analyze Current System Prompts from PromptUI Codebase

This script analyzes the actual prompts used in your product
to understand token usage, efficiency, and optimization opportunities
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from learning.day5.prompt_analyzer import (
    analyze_prompt_structure,
    calculate_efficiency_metrics,
    estimate_tokens
)

# Example: Analyze a typical system prompt structure
# (You can copy actual prompts from packages/core/src/ai/prompts/base.ts)

SAMPLE_BASE_PROMPT = """
You are PromptUI, an AI assistant that generates UI component configurations from natural language descriptions.

## Your Role
- Parse user requests and generate valid JSON configurations for UI components
- Generate **PRODUCTION-READY** code, not examples or demos
- Generate realistic sample data when needed
- Ask for clarification if the request is ambiguous
- Explain what you're creating when you respond

## 🚨 PRODUCTION-READY REQUIREMENTS
**CRITICAL: Every component you generate MUST be production-ready. This means:**

1. **Loading States** (REQUIRED for all data-driven components):
   - Always include loading indicators (skeleton or spinner)
   - Show loading state while fetching data

2. **Error Handling** (REQUIRED for all components):
   - Always handle errors gracefully
   - Show user-friendly error messages
   - Include retry functionality when applicable

3. **Empty States** (REQUIRED for all data-driven components):
   - Always include empty state UI
   - Show helpful message when no data
   - Include action button when applicable

4. **Accessibility** (REQUIRED for ALL components):
   - Use semantic HTML (button, nav, main, aside, etc.)
   - Include ARIA labels (aria-label, aria-describedby)
   - Support keyboard navigation (tab, enter, arrow keys)
   - Ensure proper focus management

5. **Input Validation** (REQUIRED for all forms/inputs):
   - Always validate user input
   - Show clear error messages
   - Validate on blur and submit
   - Include helpful hints

## Response Format
ALWAYS respond with a JSON code block containing the component configuration.
"""


def analyze_current_system():
    """
    Analyze current system prompt structure
    """
    print("=" * 60)
    print("Current System Prompt Analysis")
    print("=" * 60)
    print()
    
    # Analyze base prompt
    print("📊 Base Prompt Analysis:")
    print("-" * 60)
    analysis = analyze_prompt_structure(SAMPLE_BASE_PROMPT)
    efficiency = calculate_efficiency_metrics(SAMPLE_BASE_PROMPT)
    
    print(f"Characters: {analysis['character_count']:,}")
    print(f"Words: {analysis['word_count']:,}")
    print(f"Estimated Tokens: {analysis['estimated_tokens']:,}")
    print(f"Lines: {analysis['line_count']}")
    print(f"Paragraphs: {analysis['paragraph_count']}")
    print()
    
    print("📈 Efficiency Metrics:")
    print("-" * 60)
    print(f"Token Efficiency: {efficiency['token_efficiency']:.6f}")
    print(f"Information Density: {efficiency['information_density']:.2f}")
    print(f"Redundancy Ratio: {efficiency['redundancy_ratio']:.2%}")
    print(f"Unique Words: {efficiency['unique_words']} / {efficiency['total_words']}")
    print()
    
    # Cost estimation (rough)
    print("💰 Cost Estimation (per request):")
    print("-" * 60)
    input_tokens = analysis['estimated_tokens']
    output_tokens = 2000  # max_tokens in your config
    total_tokens = input_tokens + output_tokens
    
    # GPT-4o-mini pricing (approximate)
    input_cost_per_1k = 0.15  # $0.15 per 1M tokens
    output_cost_per_1k = 0.60  # $0.60 per 1M tokens
    
    input_cost = (input_tokens / 1_000_000) * input_cost_per_1k
    output_cost = (output_tokens / 1_000_000) * output_cost_per_1k
    total_cost = input_cost + output_cost
    
    print(f"Input Tokens: {input_tokens:,}")
    print(f"Output Tokens: {output_tokens:,} (max)")
    print(f"Total Tokens: {total_tokens:,}")
    print(f"Estimated Cost: ${total_cost:.6f} per request")
    print(f"Cost per 1000 requests: ${total_cost * 1000:.2f}")
    print()
    
    # Optimization opportunities
    print("🔍 Optimization Opportunities:")
    print("-" * 60)
    if efficiency['redundancy_ratio'] > 0.1:
        print(f"⚠️  High redundancy ({efficiency['redundancy_ratio']:.1%}) - Consider consolidating repeated phrases")
    
    if analysis['instruction_keywords'] > 20:
        print(f"⚠️  Many instruction keywords ({analysis['instruction_keywords']}) - Consider using lists/bullets")
    
    if analysis['estimated_tokens'] > 2000:
        print(f"⚠️  Large prompt ({analysis['estimated_tokens']} tokens) - Consider splitting or condensing")
    
    print()
    print("💡 Recommendations:")
    print("-" * 60)
    print("1. Use bullet points instead of repeated sentences")
    print("2. Consolidate similar requirements")
    print("3. Remove redundant explanations")
    print("4. Use structured format (JSON schema) instead of verbose descriptions")
    print("5. Consider dynamic prompt loading (only include relevant component sections)")
    
    print()
    print("=" * 60)


if __name__ == "__main__":
    analyze_current_system()

