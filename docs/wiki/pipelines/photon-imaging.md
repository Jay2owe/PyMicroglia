# Register photon images and keep raw counts

## Summary

`photon_imaging` registers a multichannel bioluminescence time-lapse on transmitted
light and creates photon-aware videos and quality-control products.

## Scientific Boundary

The registered TIFF stores raw transformed counts and is the scientific output.
Variance stabilization, display percentiles, legends, timestamps, and movies
are display products and must not be used for quantitative measurement.

Check the channel order before running. Use time, channel, row and column axes with bioluminescence first, transmitted light second and the red signal third. The optional fourth channel is green. Registration uses the second channel.

## Main Parameters

Use `pymicroglia describe photon_imaging` for the full live list.

| Parameter | Default | Meaning |
|---|---:|---|
| `source` | required | Input multichannel TIFF or OME-TIFF. |
| `fps` | `4.0` | Video frame rate. |
| `crf` | `18` | MP4 quality setting; lower values make larger, higher-quality files. |
| `compression_level` | `4` | TIFF compression level. |
| `anscombe_offset` | `0.375` | Anscombe transform constant; not a cosmetic tuning parameter. |
| `videos` | `true` | Render display products after the registered TIFF. |
| `if_exists` | `"version"` | Existing run-folder policy. |
| `reuse` | `true` | Reuse an exact existing run or upstream result. |

## Example to inspect

![Trace panel with synthetic data](../plots/images/trace_panel.webp){ loading=lazy }

**Trace panel.** Check the extracted signal for abrupt changes before estimating its period. [See the example and settings](../plots/image-checks.md).

## Outputs

- Registered raw-count TIFF.
- Registration shifts and residual checks.
- Photon-aware display frames and quality-control panels.
- Videos when `videos=True`.
- `manifest.json`, `REPORT.md`, and run provenance.

## Python

```python
from pymicroglia.pipelines.photon_imaging import run

manifest = run(
    r"C:\path\to\bioluminescence.ome.tif",
    videos=False,
    claim="produce a registered raw-count stack for quantitative review",
)
```

`videos=False` stops after the scientific registered stack and its review
artefacts.

## See Also

- [Pipeline index](README.md)
- [Analysis flow](../concepts/analysis-flow.md)
- [Action index](../actions/README.md)
