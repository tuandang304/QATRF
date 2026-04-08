import pytest
from qatrf.evaluation.metrics import (
    compute_exact_match,
    compute_f1,
    compute_recall_at_k,
    compute_mrr,
)


class TestExactMatch:
    def test_identical(self):
        assert compute_exact_match("Steve Jobs", "Steve Jobs") == 1.0

    def test_case_insensitive(self):
        assert compute_exact_match("steve jobs", "Steve Jobs") == 1.0

    def test_article_stripped(self):
        assert compute_exact_match("the president", "president") == 1.0

    def test_mismatch(self):
        assert compute_exact_match("Bill Gates", "Steve Jobs") == 0.0


class TestF1:
    def test_perfect(self):
        assert compute_f1("apple pie", "apple pie") == 1.0

    def test_partial_overlap(self):
        score = compute_f1("apple pie recipe", "apple pie")
        assert 0 < score < 1.0

    def test_no_overlap(self):
        assert compute_f1("banana", "apple") == 0.0


class TestRecallAtK:
    def test_all_relevant_retrieved(self):
        assert compute_recall_at_k(["d0", "d1", "d2"], ["d0", "d1"], k=3) == 1.0

    def test_partial_recall(self):
        assert compute_recall_at_k(["d0", "d2", "d3"], ["d0", "d1"], k=3) == 0.5

    def test_none_retrieved(self):
        assert compute_recall_at_k(["d2", "d3"], ["d0", "d1"], k=2) == 0.0


class TestMRR:
    def test_first_is_relevant(self):
        assert compute_mrr(["d0", "d1", "d2"], ["d0"]) == 1.0

    def test_second_is_relevant(self):
        assert compute_mrr(["d1", "d0", "d2"], ["d0"]) == 0.5

    def test_not_found(self):
        assert compute_mrr(["d1", "d2"], ["d0"]) == 0.0
