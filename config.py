import os
import tempfile

RESULTS_DB_PATH = os.environ.get("RESULTS_DB_PATH", "results.db")

# Where an s3:// RESULTS_DB_PATH is downloaded to. DuckDB always reads a local
# file; see source.py.
RESULTS_CACHE_DIR = os.environ.get("RESULTS_CACHE_DIR", tempfile.gettempdir())
