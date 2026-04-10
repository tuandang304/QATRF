import sys
from pathlib import Path

# Thêm đường dẫn src vào PYTHONPATH
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from qatrf.pipeline.qatrf_pipeline import QATRFPipeline

print("Initializing QATRFPipeline with use_llm_classifier=True...")
# Khởi tạo Pipeline dùng LLM Classifier thay cho BERT
pipeline = QATRFPipeline(use_llm_classifier=True, llm_classifier_model="deepseek-r1:14b")

# Sample corpus
documents = [
    "Apple Inc. was founded by Steve Jobs, Steve Wozniak, and Ronald Wayne in 1976.",
    "Dark matter is a hypothetical form of matter that appears not to interact with electromagnetic fields.",
    "Facebook acquired Instagram in 2012 for approximately $1 billion.",
    "Instagram's main competitors around 2020 included Snapchat and TikTok.",
]
doc_ids = ["doc1", "doc2", "doc3", "doc4"]

print("Indexing documents for the test...")
pipeline.index(documents, doc_ids)

query = "Which competitors did the company that acquired Instagram have in 2020?"
print(f"\n======================================")
print(f"Testing Query: '{query}'")
print(f"======================================")

# Thực hiện truy vấn
result = pipeline.retrieve(query)

print("\n--- 1. Phân loại câu hỏi (LLM Classifier) ---")
print(f"Probabilities: {result.query_type_probs}")

print("\n--- 2. Trọng số kết hợp hệ thống (Adaptive Fusion) ---")
print(f"Weights: {result.fusion_weights}")

print("\n--- 3. Top Kết quả tìm kiếm (Retrieved Docs) ---")
for idx, doc in enumerate(result.retrieved_docs):
    print(f"[{idx+1}] Score: {doc['score']:.4f} | {doc['text']}")

print("\nHoàn tất chạy thử.")
