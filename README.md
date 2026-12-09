# apple-depth

Convert an image or video into a colour depth image/video with Apple's
Depth Pro 2 (`depth_pro_2`), running via PyTorch MPS on Apple silicon
or CUDA where available. Red is near, blue is far; infinitely far
(e.g. sky) is clipped to the far colour.

## Usage

```bash
just image photo.jpg                            # -> photo-depth.png
just image photo.jpg out.png                    # explicit output
just video clip.mp4                             # -> clip-depth.mp4
just video clip.mp4 out.mp4 --max-width 1280    # extra main.py args pass through

uv run python main.py photo.jpg                 # same, without just
uv run python main.py clip.mp4 -o out/depth.mp4 # explicit output
```

Options:

- `-m s|b|l|h` — model size (default `s`; larger = sharper, slower, more RAM)
- `--window 16 --overlap 4` — video clip length/overlap (buffered mode)
- `--max-width 1280` — downscale wide inputs for speed/memory (unset = full res)
- `--precision auto|bf16|fp16|fp32` — autocast precision (default auto)
- `--device auto|cuda|mps|cpu` — device (default auto: CUDA if available,
  else MPS, else CPU)

Image focal length is read from EXIF when present; otherwise (and for
video) the shared focal-length estimator predicts it. Video output keeps
the input frame rate and resolution, has no audio track, and uses a
colour scale fixed from the first frame so colours do not flicker.

Invalid input (missing file, `--overlap` not in `0 <= overlap < window`,
`--max-width < 1`, output suffix not matching the input type, or output
path equal to the input path) prints the usage message plus
`main.py: error: <message>` to stderr and exits `2`. Runtime failures
exit `1`; success exits `0`.

## Layout

- `main.py` — thin shim delegating to `apple_depth.cli.main`
- `apple_depth/schema.py` — enums (`ModelPreset`, `Precision`, `Device`),
  `Config`, `ModelBundle`
- `apple_depth/config.py` — argument parsing, validation, output naming
- `apple_depth/model.py` — model loading and prediction colourisation
- `apple_depth/processing.py` — image/video prediction, resizing, peak RSS
- `apple_depth/cli.py` — orchestration: parse → validate → load → dispatch

## Notes

- First run downloads the S weights + focal estimator (~190 MB) into the
  torch hub cache; later runs reuse them.
- Verified on an M4 Pro (24 GB): 1920x1440 image in ~4 s; the same size
  video at window 16 runs at ~0.27 fps (MPS bf16). For long/full-HD video
  prefer `--max-width 1280` (or lower) and/or a smaller `--window`.
- Model weights are under the Apple MLR license (research use only);
  code is Apple's `ml-depth-pro-2` package.
