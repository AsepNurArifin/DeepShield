import pytest
from models.fact_checker.verdict_layer import FactChecker
from models.fact_checker.retrieval import RetrievalModule, SourceCredibilityScorer


class TestRetrievalModule:
    def test_add_and_search(self):
        module = RetrievalModule()
        docs = [
            {"text": "Indonesia is a country in Southeast Asia", "source": "example.com", "credibility_score": 0.8},
            {"text": "Jakarta is the capital of Indonesia", "source": "example.com", "credibility_score": 0.9},
        ]
        module.add_documents(docs)
        results = module.search("capital of Indonesia", k=2)
        assert len(results) > 0
        assert "text" in results[0]

    def test_multi_source_retrieval(self):
        module = RetrievalModule()
        docs = [
            {"text": "Fact one from source A", "source": "source_a.com", "credibility_score": 0.8},
            {"text": "Fact two from source B", "source": "source_b.com", "credibility_score": 0.7},
            {"text": "Fact three from source A", "source": "source_a.com", "credibility_score": 0.9},
        ]
        module.add_documents(docs)
        results = module.multi_source_retrieval("fact", k=3)
        assert len(results) <= 3


class TestSourceCredibilityScorer:
    def test_trusted_domains(self):
        scorer = SourceCredibilityScorer()
        assert scorer.score_source("https://reuters.com/article") > 0.9
        assert scorer.score_source("https://unknown-site.com") < 0.5

    def test_freshness(self):
        scorer = SourceCredibilityScorer()
        recent = scorer._freshness_score("2026-06-01T00:00:00Z")
        old = scorer._freshness_score("2020-01-01T00:00:00Z")
        assert recent > old


class TestFactChecker:
    def test_verdict_output_structure(self):
        checker = FactChecker()
        result = checker.verify_claim("Test claim about Indonesia")
        assert "claim" in result
        assert "verdict" in result
        assert "confidence_scores" in result
        assert "evidence" in result
        assert "credibility_assessment" in result
