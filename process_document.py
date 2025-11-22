import json
import os
from document_processor import DocumentProcessor
import config

def main():
    print("="*70)
    print("STEP 1: Document Processing")
    print("="*70)
    
    config.create_directories()
    
    if not os.path.exists(config.PDF_PATH):
        print(f"\nERROR: PDF not found at {config.PDF_PATH}")
        return
    
    print(f"\nProcessing PDF...")
    processor = DocumentProcessor(config.PDF_PATH)
    
    chunks = processor.process_document()
    processor.close()
    
    print(f"\nSaving {len(chunks)} chunks to {config.CHUNKS_PATH}...")
    with open(config.CHUNKS_PATH, 'w', encoding='utf-8') as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)
        
    print("\nDone.")

if __name__ == "__main__":
    main()