# 001 — Refactor `main.py` into modules

- Status: awaiting human review — do not implement until approved
- Date: 2026-12-09
- Scope lock (agreed in planning):
  - Split into modules; internal APIs break freely
  - External breaks approved: add explicit `cuda` device choice; unify validation errors to `parser.error`
  - Keep `main.py` as thin shim; `justfile` unchanged
  - Add pure-function tests only (no model download, no inference)

## Overall task

- `main.py` is 397 lines mixing: CLI parsing, validation, model loading, image prediction, video prediction, resizing, colourisation, timing/logging, peak-memory reporting
- Split into `apple_depth/` package with one responsibility per module
- Replace stringly-typed config and leaked `dict[str, Tensor]` prediction with typed values
- Remove duplicated output-suffix logic
- Preserve all other behaviour byte-for-byte where observable (see Non-goals)

## Current state (problems to fix)

- `Config` fields `preset` / `precision` / `device_name` are bare `str`, valid only by `argparse` choices
- Repeated suffix logic: `default_output()` and again in `main()` validation
- `predict_image` / `predict_video` take 5–7 positional arguments unpacked from `Config`
- `required_tensors()` returns a loose dict; callers index `prediction["focallength_px"]` directly
- Validation in `main()` is imperative `logger.error` + `return 2` scattered as ifs
- `parse_args()` needs a `cast` per field (argparse `Namespace` is untyped)
- Timing / elapsed logging duplicated between image and video paths

## Adjacent tasks (out of scope, separate specs if wanted)

- Console-script entry point (`apple-depth` command) — shim stays for now
- End-to-end / mocked-model pipeline tests — later spec
- `peak_rss_gb()` platform units: `ru_maxrss` is bytes on macOS, KiB on Linux — fix opportunistically in §5 or defer
- Upstream `depth_pro_2` API upgrades
- Any change to model defaults, flags, or output naming beyond the two approved breaks

## Non-goals (must not change)

- Defaults: model `s`, precision `auto`, device `auto`, `--window 16`, `--overlap 4`, `--max-width` unset
- Colour behaviour: red near → blue far; video colour scale fixed from first frame (no flicker)
- Focal length scaled by resize factor for images; video uses estimator
- Video: buffered mode, input fps preserved (fallback 30.0), no audio track
- PNG `compress_level=1`; exit codes `0` success / `1` runtime failure / `2` invalid input

## Proposed layout

```text
apple_depth/
  __init__.py        package marker, no logic
  schema.py          enums + Config + ModelBundle
  config.py          parse_args, validate, is_video, expected_suffix, default_output
  model.py           load_model, required_tensors (internal), colorize_prediction
  processing.py      resize_to_width, predict_image, decode_frames, predict_video
  cli.py             main(): parse -> validate -> load -> dispatch -> peak RSS
main.py              shim only: import cli.main, exit with its return code
tests/
  test_config.py
  test_processing.py
  test_model.py
```

## Key constants / config values

| Constant | Value |
|---|---|
| Model presets | `s→depthpro2-s`, `b→depthpro2-b`, `l→depthpro2-l`, `h→depthpro2-h` |
| Precisions | `bf16`, `fp16`, `fp32` (+ `auto` = None upstream) |
| Devices | `auto`, `cuda`, `mps`, `cpu` (`auto` → upstream `default_device()`) |
| Defaults | model `s`; precision `auto`; device `auto`; window `16`; overlap `4`; max-width unset |
| Output suffixes | image `.png`, video `.mp4`; default name `<stem>-depth.<ext>` |
| Video extensions | upstream `VIDEO_EXTENSIONS` (single source, do not copy) |
| Resize | PIL `LANCZOS`, never upscale, min height 1 |
| Video decode | stream threads `AUTO`; fps from stream `average_rate`, fallback `30.0` |
| Video inference | `mode="buffered"`, window/overlap from config |
| PNG write | `compress_level=1` |
| Exit codes | `0` ok, `1` runtime (`OSError`/`RuntimeError`/`ValueError`), `2` invalid input |

## Design (pseudo-code only)

### `schema.py`
```text
ModelPreset(StrEnum):     S="depthpro2-s" B="depthpro2-b" L="depthpro2-l" H="depthpro2-h"
Precision(StrEnum):       AUTO, BF16, FP16, FP32
Device(StrEnum):          AUTO, CUDA, MPS, CPU
Config(msgspec.Struct):   input_path, output_path, preset: ModelPreset,
                          precision: Precision, device: Device,
                          window: int, overlap: int, max_width: int | None
ModelBundle(NamedTuple):  model, transform
```

### `config.py`
```text
parse_args(argv) -> Config:
  build ArgumentParser (choices derived from enums above; device includes cuda)
  read namespace fields (casts confined to this function only)
  output = explicit -o or default_output(input)
  model letter -> ModelPreset member
validate(config) -> error message | None:
  input is a file
  0 <= overlap < window
  max_width is None or >= 1
  output suffix == expected_suffix(input)
  output resolved != input resolved
expected_suffix(path) -> ".mp4" if is_video(path) else ".png"   # single source of truth
```

### `model.py`
```text
load_model(preset, precision, device) -> ModelBundle:
  device = default_device() if AUTO else torch.device(name)
  precision = None if AUTO else PRECISIONS[name]
  log loading / loaded; return bundle
required_tensors(prediction) -> dict:        # stays internal to this module
  drop None values; raise ValueError if inverse_depth / focallength_px missing
colorize_prediction(prediction, scale=None) -> (rgb, scale, focal_px):
  tensors = required_tensors(prediction)
  inverse = inverse_metric_depth(tensors)
  scale = color_scale(inverse) if scale is None else scale
  return colorize(inverse, scale), scale, float(tensors["focallength_px"])
```

### `processing.py`
```text
resize_to_width(image, max_width) -> (image, scale):   # unchanged semantics
predict_image(config, bundle) -> None:
  load_rgb -> resize -> scale f_px -> infer -> colorize_prediction -> save PNG, log timing
decode_frames(container, stream, bundle, max_width) -> Iterator[Tensor]:  # unchanged
predict_video(config, bundle) -> None:
  open container -> decode -> infer_video(buffered) -> colorize_prediction(per frame)
  first frame fixes scale; progress log every `window` frames; raise if 0 frames
```

### `cli.py` + `main.py` shim
```text
main(argv=None) -> int:
  config = parse_args(argv)
  error = validate(config)
  if error: parser behaviour — print usage+error to stderr, exit 2
  mkdir output parent
  try: bundle = load_model(...); dispatch image|video by is_video(input)
  except (OSError, RuntimeError, ValueError): log exception, return 1
  log peak RSS; return 0
main.py: from apple_depth.cli import main; sys.exit(main())   # guard: __main__
```

### Validation-error unification (approved external break)
- Before: `logger.error(...)` + `return 2` from `main()`
- After: one path — `ArgumentParser.error(msg)` (stderr + usage, exit 2)
- Implementation note for reviewer: `parse_args` must retain a parser handle or `main` re-creates the error path; pick one, no duplicate parsers

## TODO list

> Rules: one section at a time; stop for human review/commit after each. App must stay runnable after every section (no blind dependency on later sections). Commit hash recorded here when human commits and next section is requested.

### §1 Characterization tests (pin current behaviour first)
- Add dev dependency: `uv add --dev pytest`
- Tests import pure functions from current `main.py`: `parse_args`, `default_output`, `is_video`, `resize_to_width`, `required_tensors`
- Cases: defaults + model mapping; image/video default output; extension case-insensitivity; resize no-op/downscale/scale-factor/min-height; missing-key and None-dropping in `required_tensors`
- Verify: `uv run pytest` green against unmodified `main.py`; zero model downloads
- Human reviewer criterion: test list covers the cases above; no test touches network/model
- Commit: ba870bc

### §2 `schema.py` + `config.py` extraction
- Move `Config` → typed enums in `schema.py`; move `parse_args`, `is_video`, `default_output` to `config.py`
- Add `expected_suffix()`; delete duplicated suffix logic from `main()`
- Add `cuda` to `--device` choices; keep short model letters `s|b|l|h`
- `main.py` rewired to import from new modules; behaviour otherwise unchanged this section
- Verify: `just check` + `uv run pytest` green; `uv run python main.py --help` shows `cuda`
- Human reviewer criterion: `--help` output; diff shows no behaviour change beyond `cuda` choice
- Commit: b97fd1a

### §3 Unified validation
- Extract `validate(config)`; all invalid-input paths go through `parser.error` (exit 2, stderr)
- Remove `return 2` ladder from `main()`
- Tests: each invalid case asserts exit 2 (overlap≥window, `max_width<1`, suffix mismatch, input==output, missing input file)
- Verify: `just check` + `uv run pytest`; manual run with bad `--overlap` shows usage on stderr
- Human reviewer criterion: exit code + stderr format checked by hand once
- Commit: pending

### §4 `model.py` extraction
- Move `MODEL_PRESETS`/`PRECISIONS`/`Transform`/`load_model`/`required_tensors`; add `ModelBundle` and `colorize_prediction`
- `predict_image` / `predict_video` rewritten onto `colorize_prediction` (same colours, same first-frame scale logic)
- Tests: `colorize_prediction` missing-key raises; tiny synthetic tensors return expected rgb shape/scale/focal
- Verify: `just check` + `uv run pytest`
- Human reviewer criterion: colour output of one small image unchanged vs §2 (compare file exists + dimensions in log)
- Commit: pending

### §5 `processing.py` + `cli.py` + shim
- Move `resize_to_width`, `predict_image`, `decode_frames`, `predict_video`, `peak_rss_gb`
- Signatures become `(config, bundle)`; shared elapsed-time log helper for image/video
- `cli.main()` owns orchestration; `main.py` reduced to shim
- Optional (reviewer decides): platform-correct `ru_maxrss` units
- Verify: `just check` + `uv run pytest`; smoke `just image` and `just video` on a small `media/` sample
- Human reviewer criterion: both smoke outputs written with correct suffix/dimensions; `main.py` is shim-only (~10 lines)
- Commit: pending

### §6 Docs + final verification
- `README.md`: document `--device cuda` option, new validation error format, package layout
- Full run: `just check`, `uv run pytest`, one image + one short video smoke at `--max-width` small
- Human reviewer criterion: README diff matches actual `--help`; smoke logs show fps/frames written, exit 0
- Commit: pending

## Risks

- `argparse` casts: keep confined to `parse_args`; `ty` must stay at zero errors without suppressions
- `parser.error` unification touches exit paths — §3 tests must lock exit code 2 before §5 rewires `main`
- Colour regression risk in §4: mitigated by scale/focal assertions on synthetic tensors + image smoke compare
- Module move breaks test imports — update imports in the same section as each move, never later

## Verification checklist (every section)

- `just check` — ruff format, ruff check, `ty check` all pass
- `uv run pytest` — green, no downloads
- Stop. Human reviews, human commits, record hash above, then request next section
