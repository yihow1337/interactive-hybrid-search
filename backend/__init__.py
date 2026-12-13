"""Interactive hybrid search system (IR term project, NTUT CSIE, Fall 2026).

Importing this package sets two process-wide switches that have to be in place before
PyTorch / FAISS are imported:

* ``KMP_DUPLICATE_LIB_OK`` - on Windows both PyTorch and faiss-cpu ship their own OpenMP
  runtime; without this flag the second one aborts the process.
* ``TOKENIZERS_PARALLELISM`` - the HuggingFace tokenizers must not fork worker threads
  inside the FastAPI thread pool.
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
