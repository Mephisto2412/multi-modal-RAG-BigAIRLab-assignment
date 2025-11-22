import subprocess
import sys

def run_step(cmd, desc):
    print(f"\n--- {desc} ---")
    res = subprocess.run(cmd, shell=True)
    if res.returncode != 0:
        print("FAILED")
        sys.exit(1)

if __name__ == "__main__":
    run_step("python config.py", "Setup Config")
    run_step("python process_document.py", "Ingest & Chunk")
    run_step("python create_embeddings.py", "Build Vector & BM25 Index")
    print("\n Pipeline Ready! Run: streamlit run app.py")