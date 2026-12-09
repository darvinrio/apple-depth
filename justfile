check:
    uv run ruff format .
    uv run ruff check . --fix
    uv run ruff check .
    uv run ty check
