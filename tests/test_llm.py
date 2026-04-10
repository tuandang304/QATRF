import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from qatrf.classifier.query_classifier import LLMQueryClassifier

print("Attempting to run LLMQueryClassifier against local Ollama...")
classifier = LLMQueryClassifier(model="deepseek-r1:14b")
query = "What is the capital of France?"

try:
    print(f"Query: '{query}'")
    probs = classifier.classify(query)
    print("Probabilities:", probs)
except Exception as e:
    print(f"Error accessing Ollama: {e}")
    print("If Ollama is not running, this is expected.")
