"""Scientific reconstruction engines, isolated by package and worker process.

Import an engine's runner only inside a spawned job child. HTTP handlers use the
lightweight registry; they never change sys.path or install global module aliases.
"""
