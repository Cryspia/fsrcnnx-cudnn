# Local-only test assets

The `assets/` directory is gitignored. Drop your own test files at:

- `assets/images/{01..06}.jpg` — natural-image stills used by
  `tools/validate_pytorch.py`. Any 6 photos work; they get
  resized to a fixed luma plane before the libplacebo render.
- `assets/videos/01.mp4` — the canonical benchmark source for
  `tools/benchmark_video.py` and `tools/benchmark_all.py`.
  Recommended: a 1080p 24fps clip with reasonable detail. Tools
  rescale it to each variant's nominal source resolution (1080p
  for x2, 720p for x3, 540p for x4) via lanczos before timing.
  `02.mp4`–`04.mp4` are optional spare slots for ad-hoc tests at
  other native resolutions.
