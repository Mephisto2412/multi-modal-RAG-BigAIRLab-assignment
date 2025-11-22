import json
import os
from vector_store import VectorStore
import config

def main():
    print("STEP 2: Creating Hybrid Embeddings")
    
    if not os.path.exists(config.CHUNKS_PATH):
        print("Error: Chunks not found.")
        return
        
    with open(config.CHUNKS_PATH, 'r', encoding='utf-8') as f:
        chunks = json.load(f)
    
    print(f"Loaded {len(chunks)} chunks.")
    
    vector_store = VectorStore()
    vector_store.create_embeddings(chunks)
    vector_store.save(config.VECTOR_STORE_PATH)
    
    print("COMPLETE. Hybrid Index Created.")

if __name__ == "__main__":
    main()