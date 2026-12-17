import os
import tempfile

RESULTS_DB_PATH = os.environ.get("RESULTS_DB_PATH", "results.db")

# Where an s3:// RESULTS_DB_PATH is downloaded to. DuckDB always reads a local
# file; see source.py.
RESULTS_CACHE_DIR = os.environ.get("RESULTS_CACHE_DIR", tempfile.gettempdir())

# The SQLite account store (auth.py). Must be writable and persist across
# restarts; the container points it at the /state volume.
USERS_DB_PATH = os.environ.get("USERS_DB_PATH", "users.db")

# Given to the `admin` account seeded when the store has no admin at all, and
# read at no other time. It is public -- it is in this repository -- so the
# seeded account must change it at first sign-in.
ADMIN_INITIAL_PASSWORD = os.environ.get("ADMIN_INITIAL_PASSWORD", "Admin123")

# Lifetime of a sign-in, cookie and server-side session alike.
SESSION_TTL_HOURS = float(os.environ.get("SESSION_TTL_HOURS", "8"))
