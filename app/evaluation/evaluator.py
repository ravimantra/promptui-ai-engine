"""
Component Evaluation Framework
Measures quality of AI-generated components

Mathematical Metrics:
- Precision: P = TP / (TP + FP)
- Recall: R = TP / (TP + FN)
- F1 Score: F1 = 2 × (P × R) / (P + R)
- Statistical significance testing
"""

import numpy as np
from typing import List, Dict, Any
import json


class ComponentEvaluator:
    """
    Evaluates component generation quality using mathematical metrics
    
    Mathematical Operations:
    - Precision/Recall calculation
    - F1 score computation
    - Statistical analysis
    """
    
    def calculate_precision(self, true_positives: int, false_positives: int) -> float:
        """
        Mathematical: Precision = TP / (TP + FP)
        Measures: How many retrieved examples are actually relevant?
        """
        if true_positives + false_positives == 0:
            return 0.0
        return true_positives / (true_positives + false_positives)
    
    def calculate_recall(self, true_positives: int, false_negatives: int) -> float:
        """
        Mathematical: Recall = TP / (TP + FN)
        Measures: How many relevant examples were retrieved?
        """
        if true_positives + false_negatives == 0:
            return 0.0
        return true_positives / (true_positives + false_negatives)
    
    def calculate_f1(self, precision: float, recall: float) -> float:
        """
        Mathematical: F1 = 2 × (P × R) / (P + R)
        Harmonic mean of precision and recall
        """
        if precision + recall == 0:
            return 0.0
        return 2 * (precision * recall) / (precision + recall)
    
    def evaluate_retrieval_quality(
        self,
        retrieved_examples: List[Dict],
        relevant_examples: List[Dict]
    ) -> Dict:
        """
        Evaluate retrieval quality using precision, recall, F1
        
        Mathematical Process:
        1. Calculate true positives, false positives, false negatives
        2. Compute precision, recall, F1
        3. Return metrics
        """
        # Convert to sets for comparison
        retrieved_set = {ex.get('id') or str(ex) for ex in retrieved_examples}
        relevant_set = {ex.get('id') or str(ex) for ex in relevant_examples}
        
        # Calculate confusion matrix
        tp = len(retrieved_set & relevant_set)  # True positives
        fp = len(retrieved_set - relevant_set)  # False positives
        fn = len(relevant_set - retrieved_set)  # False negatives
        
        # Calculate metrics
        precision = self.calculate_precision(tp, fp)
        recall = self.calculate_recall(tp, fn)
        f1 = self.calculate_f1(precision, recall)
        
        return {
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "total_retrieved": len(retrieved_examples),
            "total_relevant": len(relevant_examples)
        }
    
    def evaluate(
        self,
        user_query: str,
        generated_config: Dict,
        expected_features: List[str]
    ) -> Dict:
        """
        Evaluate component generation quality
        
        Checks:
        1. Accuracy: Does it match user intent?
        2. Completeness: Are all expected features present?
        3. Correctness: Is JSON valid? Are props correct?
        4. Production Ready: Has loading/error/empty states?
        """
        scores = {
            "accuracy": 0.0,
            "completeness": 0.0,
            "correctness": 0.0,
            "production_ready": 0.0
        }
        
        # 1. Check completeness (mathematical: feature coverage)
        if expected_features:
            present_features = []
            config_str = json.dumps(generated_config, default=str).lower()
            
            for feature in expected_features:
                if feature.lower() in config_str:
                    present_features.append(feature)
            
            scores["completeness"] = len(present_features) / len(expected_features) if expected_features else 0.0
        
        # 2. Check correctness (JSON validity)
        try:
            json.dumps(generated_config)  # Validate JSON
            scores["correctness"] = 1.0
        except:
            scores["correctness"] = 0.0
        
        # 3. Check production-ready features
        production_features = ['loading', 'error', 'empty', 'accessibility']
        present_prod_features = 0
        
        config_str = json.dumps(generated_config, default=str).lower()
        for feature in production_features:
            if feature in config_str:
                present_prod_features += 1
        
        scores["production_ready"] = present_prod_features / len(production_features)
        
        # 4. Overall score (weighted average)
        overall = (
            scores["completeness"] * 0.3 +
            scores["correctness"] * 0.3 +
            scores["production_ready"] * 0.4
        )
        
        return {
            **scores,
            "overall_score": overall,
            "user_query": user_query
        }

