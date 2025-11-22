import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')

# Data Organization
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
CHROMA_DB_DIR = os.path.join(DATA_DIR, 'chroma_db')
IMAGES_DIR = os.path.join(DATA_DIR, 'images')

# File Paths
PDF_PATH = os.path.join(RAW_DATA_DIR, 'uploaded_doc.pdf')

# PASTE YOUR API KEY HERE
GOOGLE_API_KEY="YOUR_GOOGLE_API_KEY" 

TESSERACT_PATH = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# Model Configurations
EMBEDDING_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
LLM_MODEL = 'gemini-2.5-flash' 

def create_directories():
    directories = [
        DATA_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        CHROMA_DB_DIR,
        IMAGES_DIR
    ]
    for directory in directories:
        os.makedirs(directory, exist_ok=True)

if __name__ == "__main__":
    create_directories()