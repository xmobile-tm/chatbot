"""
setup_vectorstore.py
---------------------
Run this ONCE before starting the backend, and again after any manual DB changes.
After that, sync_db.py handles it hourly automatically.

Usage:
  python setup_vectorstore.py
"""

from sync_db import build_chunks, rebuild_vectorstore

if __name__ == "__main__":
    print("One-time setup: building vector store from local DB...")
    ids, chunks = build_chunks()
    rebuild_vectorstore(ids, chunks)
    print("Done. You can now start the backend with: uvicorn main:app --port 9000")
