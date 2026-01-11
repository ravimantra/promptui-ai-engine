"""
Day 9: RAG Evaluation Framework

Mathematical Metrics:
- Precision@K: Relevant in top K / K
- Recall@K: Relevant found / Total relevant
- MRR: Mean Reciprocal Rank = 1/rank of first relevant
- NDCG: Normalized Discounted Cumulative Gain
"""

from typing import List, Dict, Set
import numpy as np


class RAGEvaluator:
    """
    Evaluation framework for RAG system quality
    
    Mathematical Metrics:
    - Precision: How many retrieved are relevant
    - Recall: How many relevant were retrieved
    - F1: Harmonic mean of precision and recall
    - MRR: Mean Reciprocal Rank (position of first relevant)
    """
    
    def precision_at_k(
        self, 
        retrieved: List[str], 
        relevant: Set[str], 
        k: int
    ) -> float:
        """
        Calculate Precision@K
        
        Mathematical Formula:
        Precision@K = |relevant ∩ retrieved[:k]| / k
        
        Args:
            retrieved: List of retrieved item IDs
            relevant: Set of relevant item IDs
            k: Number of top results to consider
        
        Returns:
            Precision score (0.0 to 1.0)
        """
        if k == 0:
            return 0.0
        
        top_k = retrieved[:k]
        relevant_retrieved = len([item for item in top_k if item in relevant])
        
        return relevant_retrieved / k
    
    def recall_at_k(
        self, 
        retrieved: List[str], 
        relevant: Set[str], 
        k: int
    ) -> float:
        """
        Calculate Recall@K
        
        Mathematical Formula:
        Recall@K = |relevant ∩ retrieved[:k]| / |relevant|
        
        Args:
            retrieved: List of retrieved item IDs
            relevant: Set of relevant item IDs
            k: Number of top results to consider
        
        Returns:
            Recall score (0.0 to 1.0)
        """
        if len(relevant) == 0:
            return 0.0
        
        top_k = retrieved[:k]
        relevant_retrieved = len([item for item in top_k if item in relevant])
        
        return relevant_retrieved / len(relevant)
    
    def f1_at_k(
        self, 
        retrieved: List[str], 
        relevant: Set[str], 
        k: int
    ) -> float:
        """
        Calculate F1@K (harmonic mean of Precision and Recall)
        
        Mathematical Formula:
        F1@K = 2 × (Precision@K × Recall@K) / (Precision@K + Recall@K)
        
        Args:
            retrieved: List of retrieved item IDs
            relevant: Set of relevant item IDs
            k: Number of top results to consider
        
        Returns:
            F1 score (0.0 to 1.0)
        """
        precision = self.precision_at_k(retrieved, relevant, k)
        recall = self.recall_at_k(retrieved, relevant, k)
        
        if precision + recall == 0:
            return 0.0
        
        return 2 * (precision * recall) / (precision + recall)
    
    def mean_reciprocal_rank(
        self, 
        queries: List[Dict]
    ) -> float:
        """
        Calculate Mean Reciprocal Rank (MRR)
        
        Mathematical Formula:
        MRR = (1/N) × Σ(1/rank_i)
        where rank_i is the position of first relevant result for query i
        
        Args:
            queries: List of dicts with 'retrieved' and 'relevant' keys
        
        Returns:
            MRR score (0.0 to 1.0)
        """
        reciprocal_ranks = []
        
        for query in queries:
            retrieved = query['retrieved']
            relevant = set(query['relevant'])
            
            # Find rank of first relevant result
            for rank, item in enumerate(retrieved, start=1):
                if item in relevant:
                    reciprocal_ranks.append(1.0 / rank)
                    break
            else:
                # No relevant result found
                reciprocal_ranks.append(0.0)
        
        return np.mean(reciprocal_ranks) if reciprocal_ranks else 0.0
    
    def evaluate_rag_system(
        self, 
        test_queries: List[Dict]
    ) -> Dict:
        """
        Comprehensive evaluation of RAG system
        
        Args:
            test_queries: List of test cases, each with:
                - 'query': User query
                - 'retrieved': List of retrieved item IDs
                - 'relevant': Set of relevant item IDs
        
        Returns:
            Dictionary with all evaluation metrics
        """
        metrics = {
            'precision@1': [],
            'precision@3': [],
            'precision@5': [],
            'recall@1': [],
            'recall@3': [],
            'recall@5': [],
            'f1@1': [],
            'f1@3': [],
            'f1@5': [],
        }
        
        for test_case in test_queries:
            retrieved = test_case['retrieved']
            relevant = set(test_case['relevant'])
            
            for k in [1, 3, 5]:
                metrics[f'precision@{k}'].append(
                    self.precision_at_k(retrieved, relevant, k)
                )
                metrics[f'recall@{k}'].append(
                    self.recall_at_k(retrieved, relevant, k)
                )
                metrics[f'f1@{k}'].append(
                    self.f1_at_k(retrieved, relevant, k)
                )
        
        # Calculate averages
        results = {}
        for metric_name, values in metrics.items():
            results[metric_name] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values)
            }
        
        # Calculate MRR
        results['mrr'] = self.mean_reciprocal_rank(test_queries)
        
        return results


# Example usage
if __name__ == "__main__":
    evaluator = RAGEvaluator()
    
    # Sample test queries
    test_queries = [
        {
            'query': "Create a table with user data",
            'retrieved': ['example_1', 'example_2', 'example_3', 'example_4', 'example_5'],
            'relevant': {'example_1', 'example_3'}  # Only 1 and 3 are relevant
        },
        {
            'query': "Build a modal dialog",
            'retrieved': ['example_6', 'example_7', 'example_8', 'example_9', 'example_10'],
            'relevant': {'example_6', 'example_7', 'example_8'}  # First 3 are relevant
        },
        {
            'query': "Design a form",
            'retrieved': ['example_11', 'example_12', 'example_13', 'example_14', 'example_15'],
            'relevant': {'example_13'}  # Only 3rd one is relevant
        }
    ]
    
    # Evaluate
    results = evaluator.evaluate_rag_system(test_queries)
    
    print("=== RAG System Evaluation Results ===\n")
    
    for metric, stats in results.items():
        if isinstance(stats, dict):
            print(f"{metric}:")
            print(f"  Mean: {stats['mean']:.3f}")
            print(f"  Std:  {stats['std']:.3f}")
            print(f"  Range: [{stats['min']:.3f}, {stats['max']:.3f}]")
        else:
            print(f"{metric}: {stats:.3f}")
    
    print("\n=== Interpretation ===")
    print("Precision@K: Higher is better (more relevant in top K)")
    print("Recall@K: Higher is better (found more relevant items)")
    print("F1@K: Higher is better (balanced precision and recall)")
    print("MRR: Higher is better (relevant results appear earlier)")






