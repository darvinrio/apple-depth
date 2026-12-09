check:
    uv run ruff format .
    uv run ruff check . --fix
    uv run ruff check .
    uv run ty check

# Convert an image to a colour depth PNG: just image INPUT [OUTPUT] [extra main.py args...]
image input output='' *args:
    @case "{{output}}" in -*) uv run python main.py "{{input}}" {{output}} {{args}};; "") uv run python main.py "{{input}}" {{args}};; *) uv run python main.py "{{input}}" -o "{{output}}" {{args}};; esac

# Convert a video to a colour depth MP4: just video INPUT [OUTPUT] [extra main.py args...]
video input output='' *args:
    @case "{{output}}" in -*) uv run python main.py "{{input}}" {{output}} {{args}};; "") uv run python main.py "{{input}}" {{args}};; *) uv run python main.py "{{input}}" -o "{{output}}" {{args}};; esac
