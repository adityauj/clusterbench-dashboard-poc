#!/bin/sh
# Entrypoint for Docker and Apptainer alike.
#
# Defaults are applied here, only when unset, rather than as image ENV:
# Apptainer lets an image's ENV override the caller's environment, which would
# silently ignore a RESULTS_DB_PATH the user exported.
#
# The cd matters under Apptainer, which starts in the caller's $PWD rather than
# the image's WORKDIR; without it neither app.py nor .streamlit/config.toml is
# found.
set -eu

: "${RESULTS_DB_PATH:=/data/results.db}"
: "${USERS_DB_PATH:=/state/users.db}"
export RESULTS_DB_PATH USERS_DB_PATH

# An arbitrary --user under Docker has no home, and a read-only root
# filesystem has no writable one; Streamlit wants somewhere to write.
if [ ! -w "${HOME:-/}" ]; then
    export HOME=/tmp
fi

cd /app
python preflight.py
exec python -m streamlit run app.py "$@"
