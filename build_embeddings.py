import pandas as pd
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Load dataset
df = pd.read_csv("data/ingres_final_dataset.csv")

# Rename to keep consistent naming
df.rename(columns={"assessment_year": "year"}, inplace=True)

# Select useful metadata for saving
meta = df[[
    "state",
    "district",
    "year",
    "annual_recharge_ham_total",
    "annual_extractable_resource_ham_total",
    "annual_extraction_ham_total",
    "stage_of_extraction_pct_total",
    "net_availability_future_use_ham_total",
    "category_derived"
]].copy()

# Convert each row into a sentence (for embeddings)
sentences = []
for _, row in meta.iterrows():
    sentence = (
        f"{row['district']} district in {row['state']} for year {row['year']} "
        f"has recharge {row['annual_recharge_ham_total']}, "
        f"extractable {row['annual_extractable_resource_ham_total']}, "
        f"extraction {row['annual_extraction_ham_total']}, "
        f"stage {row['stage_of_extraction_pct_total']}%, "
        f"future availability {row['net_availability_future_use_ham_total']}, "
        f"and is categorized as {row['category_derived']}."
    )
    sentences.append(sentence)

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(sentences)
embeddings = np.array(embeddings).astype("float32")

# Build FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# Save index and metadata
faiss.write_index(index, "faiss_index.bin")
meta.to_csv("faiss_metadata.csv", index=False)

print("✅ Embeddings built and FAISS index saved.")
