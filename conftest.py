# Empty on purpose. Its mere presence makes pytest add the repo root to
# sys.path (rootdir-based import mode) when collecting tests/, so bare
# `pytest` can import root-level modules (config, db, charts, filters) the
# same way `python -m pytest` already could via sys.path[0].
