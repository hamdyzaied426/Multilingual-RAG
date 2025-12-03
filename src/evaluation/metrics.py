"""Evaluation metrics for retrieval and generation quality."""

from typing import List, Dict, Any, Optional, Set
import numpy as np
from collections import defaultdict


class RetrievalMetrics:
    """Metrics for evaluating retrieval quality."""

    @staticmethod
    def precision_at_k(
        retrieved_ids: List[str],
        relevant_ids: Set[str],
        k: int,
    ) -> float:
        """Calculate Precision@K.

        Args:
            retrieved_ids: List of retrieved document IDs (in order).
            relevant_ids: Set of relevant document IDs.
            k: Number of top results to consider.

        Returns:
            Precision@K score (0-1).
        """
        if k <= 0:
            return 0.0

        top_k = retrieved_ids[:k]
        relevant_retrieved = sum(1 for doc_id in top_k if doc_id in relevant_ids)
        return relevant_retrieved / k

    @staticmethod
    def recall_at_k(
        retrieved_ids: List[str],
        relevant_ids: Set[str],
        k: int,
    ) -> float:
        """Calculate Recall@K.

        Args:
            retrieved_ids: List of retrieved document IDs (in order).
            relevant_ids: Set of relevant document IDs.
            k: Number of top results to consider.

        Returns:
            Recall@K score (0-1).
        """
        if not relevant_ids:
            return 0.0

        top_k = retrieved_ids[:k]
        relevant_retrieved = sum(1 for doc_id in top_k if doc_id in relevant_ids)
        return relevant_retrieved / len(relevant_ids)

    @staticmethod
    def f1_at_k(
        retrieved_ids: List[str],
        relevant_ids: Set[str],
        k: int,
    ) -> float:
        """Calculate F1@K (harmonic mean of precision and recall).

        Args:
            retrieved_ids: List of retrieved document IDs.
            relevant_ids: Set of relevant document IDs.
            k: Number of top results to consider.

        Returns:
            F1@K score (0-1).
        """
        precision = RetrievalMetrics.precision_at_k(retrieved_ids, relevant_ids, k)
        recall = RetrievalMetrics.recall_at_k(retrieved_ids, relevant_ids, k)

        if precision + recall == 0:
            return 0.0

        return 2 * (precision * recall) / (precision + recall)

    @staticmethod
    def mrr(
        retrieved_ids: List[str],
        relevant_ids: Set[str],
    ) -> float:
        """Calculate Mean Reciprocal Rank (MRR).

        Args:
            retrieved_ids: List of retrieved document IDs (in order).
            relevant_ids: Set of relevant document IDs.

        Returns:
            MRR score (0-1).
        """
        for i, doc_id in enumerate(retrieved_ids):
            if doc_id in relevant_ids:
                return 1.0 / (i + 1)
        return 0.0

    @staticmethod
    def ndcg_at_k(
        retrieved_ids: List[str],
        relevance_scores: Dict[str, float],
        k: int,
    ) -> float:
        """Calculate Normalized Discounted Cumulative Gain (NDCG@K).

        Args:
            retrieved_ids: List of retrieved document IDs (in order).
            relevance_scores: Dictionary mapping doc IDs to relevance scores.
            k: Number of top results to consider.

        Returns:
            NDCG@K score (0-1).
        """
        def dcg(scores: List[float]) -> float:
            return sum(
                score / np.log2(i + 2)
                for i, score in enumerate(scores)
            )

        # Get relevance scores for retrieved docs
        retrieved_scores = [
            relevance_scores.get(doc_id, 0.0)
            for doc_id in retrieved_ids[:k]
        ]

        # Get ideal ordering
        ideal_scores = sorted(relevance_scores.values(), reverse=True)[:k]

        dcg_score = dcg(retrieved_scores)
        idcg_score = dcg(ideal_scores)

        if idcg_score == 0:
            return 0.0

        return dcg_score / idcg_score

    @staticmethod
    def average_precision(
        retrieved_ids: List[str],
        relevant_ids: Set[str],
    ) -> float:
        """Calculate Average Precision (AP).

        Args:
            retrieved_ids: List of retrieved document IDs (in order).
            relevant_ids: Set of relevant document IDs.

        Returns:
            AP score (0-1).
        """
        if not relevant_ids:
            return 0.0

        precisions = []
        relevant_found = 0

        for i, doc_id in enumerate(retrieved_ids):
            if doc_id in relevant_ids:
                relevant_found += 1
                precision = relevant_found / (i + 1)
                precisions.append(precision)

        if not precisions:
            return 0.0

        return sum(precisions) / len(relevant_ids)

    @classmethod
    def compute_all(
        cls,
        retrieved_ids: List[str],
        relevant_ids: Set[str],
        k_values: List[int] = [1, 3, 5, 10],
    ) -> Dict[str, Any]:
        """Compute all retrieval metrics.

        Args:
            retrieved_ids: List of retrieved document IDs.
            relevant_ids: Set of relevant document IDs.
            k_values: List of K values to compute metrics for.

        Returns:
            Dictionary with all metrics.
        """
        results = {
            "mrr": cls.mrr(retrieved_ids, relevant_ids),
            "average_precision": cls.average_precision(retrieved_ids, relevant_ids),
        }

        for k in k_values:
            results[f"precision@{k}"] = cls.precision_at_k(retrieved_ids, relevant_ids, k)
            results[f"recall@{k}"] = cls.recall_at_k(retrieved_ids, relevant_ids, k)
            results[f"f1@{k}"] = cls.f1_at_k(retrieved_ids, relevant_ids, k)

        return results


class GenerationMetrics:
    """Metrics for evaluating generation quality."""

    @staticmethod
    def bleu_score(
        reference: str,
        hypothesis: str,
        max_n: int = 4,
    ) -> float:
        """Calculate BLEU score.

        Args:
            reference: Reference text.
            hypothesis: Generated text.
            max_n: Maximum n-gram size.

        Returns:
            BLEU score (0-1).
        """
        try:
            from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
            from nltk.tokenize import word_tokenize

            ref_tokens = word_tokenize(reference.lower())
            hyp_tokens = word_tokenize(hypothesis.lower())

            # Use smoothing to handle short sentences
            smoothing = SmoothingFunction().method1

            # Calculate BLEU with weights for different n-grams
            weights = tuple(1.0 / max_n for _ in range(max_n))

            return sentence_bleu(
                [ref_tokens],
                hyp_tokens,
                weights=weights,
                smoothing_function=smoothing,
            )
        except Exception:
            # Fallback to simple token overlap
            ref_tokens = set(reference.lower().split())
            hyp_tokens = set(hypothesis.lower().split())
            if not hyp_tokens:
                return 0.0
            overlap = len(ref_tokens & hyp_tokens)
            return overlap / len(hyp_tokens)

    @staticmethod
    def rouge_scores(
        reference: str,
        hypothesis: str,
    ) -> Dict[str, float]:
        """Calculate ROUGE scores.

        Args:
            reference: Reference text.
            hypothesis: Generated text.

        Returns:
            Dictionary with ROUGE-1, ROUGE-2, and ROUGE-L scores.
        """
        try:
            from rouge_score import rouge_scorer

            scorer = rouge_scorer.RougeScorer(
                ["rouge1", "rouge2", "rougeL"],
                use_stemmer=True,
            )
            scores = scorer.score(reference, hypothesis)

            return {
                "rouge1": scores["rouge1"].fmeasure,
                "rouge2": scores["rouge2"].fmeasure,
                "rougeL": scores["rougeL"].fmeasure,
            }
        except Exception:
            # Fallback to simple implementation
            return GenerationMetrics._simple_rouge(reference, hypothesis)

    @staticmethod
    def _simple_rouge(reference: str, hypothesis: str) -> Dict[str, float]:
        """Simple ROUGE implementation as fallback.

        Args:
            reference: Reference text.
            hypothesis: Generated text.

        Returns:
            Dictionary with approximate ROUGE scores.
        """
        ref_tokens = reference.lower().split()
        hyp_tokens = hypothesis.lower().split()

        if not ref_tokens or not hyp_tokens:
            return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}

        # ROUGE-1 (unigram overlap)
        ref_unigrams = set(ref_tokens)
        hyp_unigrams = set(hyp_tokens)
        overlap = len(ref_unigrams & hyp_unigrams)
        precision = overlap / len(hyp_unigrams) if hyp_unigrams else 0
        recall = overlap / len(ref_unigrams) if ref_unigrams else 0
        rouge1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        # ROUGE-2 (bigram overlap)
        def get_bigrams(tokens):
            return set(zip(tokens[:-1], tokens[1:]))

        ref_bigrams = get_bigrams(ref_tokens)
        hyp_bigrams = get_bigrams(hyp_tokens)
        overlap = len(ref_bigrams & hyp_bigrams)
        precision = overlap / len(hyp_bigrams) if hyp_bigrams else 0
        recall = overlap / len(ref_bigrams) if ref_bigrams else 0
        rouge2 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        # ROUGE-L (approximate with token overlap)
        rougeL = rouge1  # Simplified

        return {"rouge1": rouge1, "rouge2": rouge2, "rougeL": rougeL}

    @staticmethod
    def exact_match(
        reference: str,
        hypothesis: str,
        normalize: bool = True,
    ) -> float:
        """Calculate exact match score.

        Args:
            reference: Reference text.
            hypothesis: Generated text.
            normalize: Whether to normalize text before comparison.

        Returns:
            1.0 if exact match, 0.0 otherwise.
        """
        if normalize:
            ref_norm = " ".join(reference.lower().split())
            hyp_norm = " ".join(hypothesis.lower().split())
            return 1.0 if ref_norm == hyp_norm else 0.0
        return 1.0 if reference == hypothesis else 0.0

    @staticmethod
    def token_f1(
        reference: str,
        hypothesis: str,
    ) -> float:
        """Calculate token-level F1 score.

        Args:
            reference: Reference text.
            hypothesis: Generated text.

        Returns:
            Token F1 score (0-1).
        """
        ref_tokens = set(reference.lower().split())
        hyp_tokens = set(hypothesis.lower().split())

        if not ref_tokens or not hyp_tokens:
            return 0.0

        overlap = len(ref_tokens & hyp_tokens)
        precision = overlap / len(hyp_tokens)
        recall = overlap / len(ref_tokens)

        if precision + recall == 0:
            return 0.0

        return 2 * precision * recall / (precision + recall)

    @classmethod
    def compute_all(
        cls,
        reference: str,
        hypothesis: str,
    ) -> Dict[str, float]:
        """Compute all generation metrics.

        Args:
            reference: Reference text.
            hypothesis: Generated text.

        Returns:
            Dictionary with all metrics.
        """
        rouge = cls.rouge_scores(reference, hypothesis)

        return {
            "bleu": cls.bleu_score(reference, hypothesis),
            "exact_match": cls.exact_match(reference, hypothesis),
            "token_f1": cls.token_f1(reference, hypothesis),
            **rouge,
        }


class AggregatedMetrics:
    """Utility for aggregating metrics across multiple samples."""

    def __init__(self):
        """Initialize metrics aggregator."""
        self.metrics: Dict[str, List[float]] = defaultdict(list)

    def add(self, metrics: Dict[str, float]) -> None:
        """Add metrics from a single sample.

        Args:
            metrics: Dictionary of metric values.
        """
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                self.metrics[key].append(value)

    def compute_summary(self) -> Dict[str, Dict[str, float]]:
        """Compute summary statistics for all metrics.

        Returns:
            Dictionary with mean, std, min, max for each metric.
        """
        summary = {}

        for key, values in self.metrics.items():
            if values:
                summary[key] = {
                    "mean": np.mean(values),
                    "std": np.std(values),
                    "min": np.min(values),
                    "max": np.max(values),
                    "count": len(values),
                }

        return summary

    def get_means(self) -> Dict[str, float]:
        """Get mean values for all metrics.

        Returns:
            Dictionary of mean values.
        """
        return {
            key: np.mean(values)
            for key, values in self.metrics.items()
            if values
        }
