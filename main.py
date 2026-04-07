"""Quick smoke test for the QATRF pipeline."""
from qatrf.pipeline.qatrf_pipeline import QATRFPipeline

DEMO_CORPUS = [
    "Apple Inc. was founded by Steve Jobs, Steve Wozniak, and Ronald Wayne in 1976.",
    "Microsoft Corporation was founded by Bill Gates and Paul Allen on April 4, 1975.",
    "Google was founded in September 1998 by Larry Page and Sergey Brin.",
    "Amazon was founded by Jeff Bezos in Bellevue, Washington on July 5, 1994.",
    "Meta Platforms, formerly Facebook, was founded by Mark Zuckerberg in 2004.",
    "Tesla was co-founded by Elon Musk, JB Straubel, Martin Eberhard, and others in 2003.",
]


def main():
    pipeline = QATRFPipeline(top_k=3, use_heuristic_classifier=True)
    pipeline.index(DEMO_CORPUS)

    queries = [
        "Who founded Apple?",
        "What is the relationship between Google and search engines?",
        "How did Microsoft connect to the personal computer revolution?",
    ]

    for query in queries:
        result = pipeline.retrieve(query)
        print(f"\nQuery : {result.query}")
        print(f"Type  : {result.query_type_probs}")
        print(f"Weights: {result.fusion_weights}")
        for i, doc in enumerate(result.retrieved_docs, 1):
            print(f"  [{i}] ({doc['score']:.3f}) {doc['text'][:80]}...")


if __name__ == "__main__":
    main()
