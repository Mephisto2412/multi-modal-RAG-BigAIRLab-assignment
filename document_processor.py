import fitz  # PyMuPDF
from PIL import Image
import pytesseract
import io
import os
import re
import shutil
import json
import time
import config
import google.generativeai as genai
from langchain_text_splitters import RecursiveCharacterTextSplitter

if config.GOOGLE_API_KEY:
    genai.configure(api_key=config.GOOGLE_API_KEY)

class DocumentProcessor:
    def __init__(self, pdf_path):
        self.pdf_path = pdf_path
        self.doc = fitz.open(pdf_path)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", ". ", " ", ""]
        )
        # Tesseract fallback
        if hasattr(config, 'TESSERACT_PATH') and config.TESSERACT_PATH:
            pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_PATH

    def clear_previous_images(self):
        if os.path.exists(config.IMAGES_DIR):
            try: shutil.rmtree(config.IMAGES_DIR)
            except: pass
        os.makedirs(config.IMAGES_DIR, exist_ok=True)

    def clean_text(self, text):
        return re.sub(r'\s+', ' ', text).strip()

    # VLM CAPTIONING 
    def describe_image_with_gemini(self, img_path, page_num):
        """
        Sends image to Gemini Flash to get a semantic description 
        optimized for Financial RAG retrieval.
        """
        try:
            model = genai.GenerativeModel('gemini-2.5-flash')
            img = Image.open(img_path)
            
            prompt = """
            Analyze this image for a financial report.
            1. If it's a Chart/Graph: Extract the title, axis labels, overall trend (up/down/flat), and key data points.
            2. If it's a Table (screenshot): Transcribe the key rows/columns.
            3. If it's a Diagram: Describe the flow or components.
            
            Output a detailed, keyword-rich paragraph.
            """
            
            # API Call with retries for rate limits
            response = model.generate_content([prompt, img])
            return response.text.strip()
            
        except Exception as e:
            print(f"   VLM Error on Page {page_num}: {e}. Falling back to OCR.")
            # Fallback to Tesseract if API fails
            try:
                return pytesseract.image_to_string(img).strip()
            except:
                return "Visual data unavailable."

    def process_document(self):
        self.clear_previous_images()
        chunks = []
        print(f"Processing: {self.pdf_path}")
        
        for page_num, page in enumerate(self.doc):
            # Text
            text_splits = self.text_splitter.create_documents([page.get_text()])
            for split in text_splits:
                chunks.append({
                    'type': 'text', 'content': self.clean_text(split.page_content),
                    'source': 'Text Report', 'page': page_num + 1, 'image_path': "None"
                })

            # JSON Tables
            tabs = page.find_tables()
            if tabs.tables:
                for table in tabs:
                    try:
                        data = table.extract()
                        if len(data) > 1:
                            header = data[0]
                            rows = [{k: v for k, v in zip(header, r) if v} for r in data[1:]]
                            chunks.append({
                                'type': 'table', 'content': f"Table Page {page_num+1}:\n{json.dumps(rows)}",
                                'source': 'Financial Table', 'page': page_num + 1, 'image_path': "None"
                            })
                    except: pass

            #  IMAGES (Raster + Snapshot) with VLM
            images_found = False
            for i, img in enumerate(page.get_images(full=True)):
                try:
                    base = self.doc.extract_image(img[0])
                    if len(base["image"]) > 1000: # Filter tiny icons
                        fname = f"p{page_num+1}_img_{i}.png"
                        self._save_and_process_image(base["image"], fname, page_num, chunks, "Chart/Figure")
                        images_found = True
                except: pass
            
            # Vector Chart Snapshot Fallback
            if not images_found and len(page.get_drawings()) > 10:
                try:
                    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
                    fname = f"p{page_num+1}_chart.png"
                    self._save_and_process_image(pix.tobytes("png"), fname, page_num, chunks, "Vector Chart Snapshot")
                except: pass
                
            # Limit Rate 
            time.sleep(1) 

        return chunks

    def _save_and_process_image(self, img_bytes, fname, page_num, chunks, source_type):
        full_path = os.path.join(config.IMAGES_DIR, fname)
        
        #  Save to Disk
        with open(full_path, "wb") as f:
            f.write(img_bytes)
            
        #  Generate Semantic Description (VLM)
        print(f"  -> Analyzing Image: {fname}...")
        description = self.describe_image_with_gemini(full_path, page_num)
        
        #  Store Chunk
        chunks.append({
            'type': 'image',
            'content': f"IMAGE VISUAL (Page {page_num+1}): {description}",
            'source': source_type,
            'page': page_num + 1,
            'image_path': fname
        })

    def close(self):
        if self.doc: self.doc.close()