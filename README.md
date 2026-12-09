# apple-depth

Convert an image or video into a colour depth image/video with Apple's
Depth Pro 2 (`depth_pro_2`), running on Apple silicon via PyTorch MPS
(no CUDA needed). Red is near, blue is far; infinitely far (e.g. sky) is
clipped to the far colour.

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
- `--device auto|mps|cpu` — device (default auto: MPS if available)

Image focal length is read from EXIF when present; otherwise (and for
video) the shared focal-length estimator predicts it. Video output keeps
the input frame rate and resolution, has no audio track, and uses a
colour scale fixed from the first frame so colours do not flicker.

## Notes

- First run downloads the S weights + focal estimator (~190 MB) into the
  torch hub cache; later runs reuse them.
- Verified on an M4 Pro (24 GB): 1920x1440 image in ~4 s; the same size
  video at window 16 runs at ~0.27 fps (MPS bf16). For long/full-HD video
  prefer `--max-width 1280` (or lower) and/or a smaller `--window`.
- Model weights are under the Apple MLR license (research use only);
  code is Apple's `ml-depth-pro-2` package.
