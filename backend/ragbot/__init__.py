"""Local RAG research assistant backend (target v1).

Phase 1 foundation only: configuration, framework-neutral document
models, and provider interfaces and app-managed embedded-runtime access
extracted from the legacy
Streamlit ``engine.py``. This package intentionally does not import the
legacy engine, mutate environment variables, contact external services,
or create storage/UI components (later roadmap phases).
"""

__version__ = "0.1.0"
