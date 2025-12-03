"""Benchmarking and evaluation framework for the RAG system."""

import time
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import json
from pathlib import Path
import numpy as np

from .metrics import RetrievalMetrics, GenerationMetrics, AggregatedMetrics


@dataclass
class BenchmarkResult:
    """Result from a benchmark run."""

    name: str
    sample_size: int
    retrieval_metrics: Dict[str, float] = field(default_factory=dict)
    generation_metrics: Dict[str, float] = field(default_factory=dict)
    latency_stats: Dict[str, float] = field(default_factory=dict)
    throughput_qps: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "name": self.name,
            "sample_size": self.sample_size,
            "retrieval_metrics": self.retrieval_metrics,
            "generation_metrics": self.generation_metrics,
            "latency_stats": self.latency_stats,
            "throughput_qps": self.throughput_qps,
            "metadata": self.metadata,
        }

    def save(self, path: Path) -> None:
        """Save results to JSON file."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)


@dataclass
class TestCase:
    """A single test case for evaluation."""

    query: str
    expected_answer: Optional[str] = None
    relevant_doc_ids: Optional[List[str]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class RAGBenchmark:
    """Benchmark framework for RAG systems."""

    def __init__(self, pipeline: Any):
        """Initialize the benchmark.

        Args:
            pipeline: RAG pipeline instance to evaluate.
        """
        self.pipeline = pipeline
        self.test_cases: List[TestCase] = []
        self.results: List[BenchmarkResult] = []

    def load_test_cases(self, path: Path) -> None:
        """Load test cases from JSON file.

        Args:
            path: Path to test cases file.
        """
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.test_cases = [
            TestCase(
                query=item["query"],
                expected_answer=item.get("expected_answer"),
                relevant_doc_ids=item.get("relevant_doc_ids"),
                metadata=item.get("metadata", {}),
            )
            for item in data
        ]

    def add_test_case(self, test_case: TestCase) -> None:
        """Add a single test case.

        Args:
            test_case: TestCase to add.
        """
        self.test_cases.append(test_case)

    def run_evaluation(
        self,
        sample_size: Optional[int] = None,
        metrics: Optional[List[str]] = None,
        k_values: List[int] = [1, 3, 5, 10],
    ) -> Dict[str, Any]:
        """Run evaluation on test cases.

        Args:
            sample_size: Number of test cases to evaluate.
            metrics: List of metrics to compute.
            k_values: K values for retrieval metrics.

        Returns:
            Dictionary with evaluation results.
        """
        metrics = metrics or ["precision", "recall", "bleu", "rouge"]

        # Select test cases
        cases = self.test_cases[:sample_size] if sample_size else self.test_cases

        if not cases:
            return {"error": "No test cases available"}

        # Initialize aggregators
        retrieval_agg = AggregatedMetrics()
        generation_agg = AggregatedMetrics()
        latencies = []

        # Run each test case
        for case in cases:
            start_time = time.time()

            # Execute query
            response = self.pipeline.query(case.query, use_cache=False)

            latency = (time.time() - start_time) * 1000
            latencies.append(latency)

            # Compute retrieval metrics if we have relevant doc IDs
            if case.relevant_doc_ids and "precision" in metrics or "recall" in metrics:
                retrieved_ids = [s["id"] for s in response.sources]
                relevant_ids = set(case.relevant_doc_ids)

                retrieval_metrics = RetrievalMetrics.compute_all(
                    retrieved_ids,
                    relevant_ids,
                    k_values=k_values,
                )
                retrieval_agg.add(retrieval_metrics)

            # Compute generation metrics if we have expected answer
            if case.expected_answer and ("bleu" in metrics or "rouge" in metrics):
                generation_metrics = GenerationMetrics.compute_all(
                    case.expected_answer,
                    response.answer,
                )
                generation_agg.add(generation_metrics)

        # Compute latency statistics
        latency_stats = {
            "avg_ms": np.mean(latencies),
            "std_ms": np.std(latencies),
            "min_ms": np.min(latencies),
            "max_ms": np.max(latencies),
            "p50_ms": np.percentile(latencies, 50),
            "p95_ms": np.percentile(latencies, 95),
            "p99_ms": np.percentile(latencies, 99),
        }

        # Compute throughput
        total_time = sum(latencies) / 1000  # Convert to seconds
        throughput_qps = len(cases) / total_time if total_time > 0 else 0

        # Aggregate results
        results = {
            "sample_size": len(cases),
            "precision_at_k": {},
            "recall_at_k": {},
            "latency_stats": latency_stats,
            "throughput_qps": throughput_qps,
        }

        # Add retrieval metrics
        retrieval_means = retrieval_agg.get_means()
        for k in k_values:
            if f"precision@{k}" in retrieval_means:
                results["precision_at_k"][str(k)] = retrieval_means[f"precision@{k}"]
            if f"recall@{k}" in retrieval_means:
                results["recall_at_k"][str(k)] = retrieval_means[f"recall@{k}"]

        if "mrr" in retrieval_means:
            results["mrr"] = retrieval_means["mrr"]

        # Add generation metrics
        generation_means = generation_agg.get_means()
        if "bleu" in generation_means:
            results["bleu"] = generation_means["bleu"]
        if "rouge1" in generation_means:
            results["rouge"] = {
                "rouge1": generation_means.get("rouge1", 0),
                "rouge2": generation_means.get("rouge2", 0),
                "rougeL": generation_means.get("rougeL", 0),
            }

        return results

    def run_latency_benchmark(
        self,
        queries: List[str],
        num_iterations: int = 10,
        warmup: int = 2,
    ) -> Dict[str, Any]:
        """Run latency benchmark.

        Args:
            queries: List of queries to benchmark.
            num_iterations: Number of iterations per query.
            warmup: Number of warmup iterations.

        Returns:
            Dictionary with latency statistics.
        """
        latencies = []

        # Warmup
        for _ in range(warmup):
            for query in queries:
                self.pipeline.query(query, use_cache=False)

        # Benchmark
        for _ in range(num_iterations):
            for query in queries:
                start_time = time.time()
                self.pipeline.query(query, use_cache=False)
                latency = (time.time() - start_time) * 1000
                latencies.append(latency)

        return {
            "total_queries": len(latencies),
            "avg_ms": np.mean(latencies),
            "std_ms": np.std(latencies),
            "min_ms": np.min(latencies),
            "max_ms": np.max(latencies),
            "p50_ms": np.percentile(latencies, 50),
            "p95_ms": np.percentile(latencies, 95),
            "p99_ms": np.percentile(latencies, 99),
            "throughput_qps": len(latencies) / (sum(latencies) / 1000),
        }

    def run_throughput_benchmark(
        self,
        queries: List[str],
        duration_seconds: float = 30.0,
    ) -> Dict[str, Any]:
        """Run throughput benchmark.

        Args:
            queries: List of queries to benchmark.
            duration_seconds: Duration to run benchmark.

        Returns:
            Dictionary with throughput statistics.
        """
        start_time = time.time()
        query_count = 0
        latencies = []
        query_idx = 0

        while time.time() - start_time < duration_seconds:
            query = queries[query_idx % len(queries)]
            query_idx += 1

            query_start = time.time()
            self.pipeline.query(query, use_cache=False)
            latency = (time.time() - query_start) * 1000
            latencies.append(latency)
            query_count += 1

        total_time = time.time() - start_time

        return {
            "total_queries": query_count,
            "duration_seconds": total_time,
            "throughput_qps": query_count / total_time,
            "avg_latency_ms": np.mean(latencies),
            "p95_latency_ms": np.percentile(latencies, 95),
        }

    def generate_report(
        self,
        results: Dict[str, Any],
        output_path: Optional[Path] = None,
    ) -> str:
        """Generate a human-readable evaluation report.

        Args:
            results: Evaluation results dictionary.
            output_path: Optional path to save report.

        Returns:
            Report as string.
        """
        lines = [
            "=" * 60,
            "RAG System Evaluation Report",
            "=" * 60,
            "",
            f"Sample Size: {results.get('sample_size', 'N/A')}",
            "",
            "Retrieval Metrics:",
            "-" * 40,
        ]

        # Precision@K
        precision_at_k = results.get("precision_at_k", {})
        for k, score in precision_at_k.items():
            lines.append(f"  Precision@{k}: {score:.4f}")

        # Recall@K
        recall_at_k = results.get("recall_at_k", {})
        for k, score in recall_at_k.items():
            lines.append(f"  Recall@{k}: {score:.4f}")

        if "mrr" in results:
            lines.append(f"  MRR: {results['mrr']:.4f}")

        lines.extend([
            "",
            "Generation Metrics:",
            "-" * 40,
        ])

        if "bleu" in results:
            lines.append(f"  BLEU: {results['bleu']:.4f}")

        rouge = results.get("rouge", {})
        for key, score in rouge.items():
            lines.append(f"  {key.upper()}: {score:.4f}")

        lines.extend([
            "",
            "Latency Statistics:",
            "-" * 40,
        ])

        latency = results.get("latency_stats", {})
        if latency:
            lines.extend([
                f"  Average: {latency.get('avg_ms', 0):.2f} ms",
                f"  P50: {latency.get('p50_ms', 0):.2f} ms",
                f"  P95: {latency.get('p95_ms', 0):.2f} ms",
                f"  P99: {latency.get('p99_ms', 0):.2f} ms",
            ])

        if "throughput_qps" in results:
            lines.extend([
                "",
                f"Throughput: {results['throughput_qps']:.2f} queries/second",
            ])

        lines.extend([
            "",
            "=" * 60,
        ])

        report = "\n".join(lines)

        if output_path:
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(report)

        return report
