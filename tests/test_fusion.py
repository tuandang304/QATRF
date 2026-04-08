import pytest
from qatrf.fusion.adaptive_fusion import AdaptiveFusion, fuse_scores


class TestAdaptiveFusion:
    def setup_method(self):
        self.fusion = AdaptiveFusion(hidden_dim=16)

    def test_weights_sum_to_one(self):
        type_probs = {"lexical": 0.6, "semantic": 0.3, "multi_hop": 0.1}
        weights = self.fusion.get_weights(type_probs)
        total = sum(weights.values())
        assert abs(total - 1.0) < 1e-5

    def test_output_keys(self):
        type_probs = {"lexical": 0.2, "semantic": 0.5, "multi_hop": 0.3}
        weights = self.fusion.get_weights(type_probs)
        assert set(weights.keys()) == {"bm25", "dense", "graph"}

    def test_weights_non_negative(self):
        type_probs = {"lexical": 0.0, "semantic": 1.0, "multi_hop": 0.0}
        weights = self.fusion.get_weights(type_probs)
        assert all(v >= 0 for v in weights.values())


class TestFuseScores:
    def test_fused_contains_all_docs(self):
        bm25 = {"d0": 1.5, "d1": 0.8}
        dense = {"d1": 0.9, "d2": 0.6}
        graph = {"d2": 0.7, "d3": 0.4}
        weights = {"bm25": 0.4, "dense": 0.4, "graph": 0.2}
        fused = fuse_scores(bm25, dense, graph, weights)
        assert set(fused.keys()) == {"d0", "d1", "d2", "d3"}

    def test_fused_scores_non_negative(self):
        bm25 = {"d0": 2.0}
        dense = {"d0": 0.9}
        graph = {"d0": 0.5}
        weights = {"bm25": 0.33, "dense": 0.34, "graph": 0.33}
        fused = fuse_scores(bm25, dense, graph, weights)
        assert fused["d0"] >= 0.0
