# Inspect images and traces

Start with the [practice setup](practice.md). In a new Python session in the extracted folder, run the [image example](https://github.com/Jay2owe/PyMicroglia/blob/main/practice_images.py) or the [tracked cell example](https://github.com/Jay2owe/PyMicroglia/blob/main/practice_grid.py). Each script creates simulated inputs and saves the images. To adjust an example, edit the corresponding call in the script and use a new output folder. The calls below use the variables prepared there.

## Check registration

Compare horizontal and vertical shifts with the residual motion in pixels. The simulated shift table is stored before plotting.

![Check registration](images/registration_figure.webp)

```python
qc.registration_figure(stack, output_dir=folder, output_name="registration_figure")
```

## Inspect bright events

The default frame has the largest affected area. Compare the event marks against the image before accepting a correction.

![Inspect bright events](images/cosmic_ray_preview.webp)

```python
qc.cosmic_ray_preview(stack, output_dir=folder, output_name="cosmic_ray_preview")
```

## Check channel intensities

Inspect the histogram with the image. The channel assignments are zero-based. Change frame to choose another time point.

![Check channel intensities](images/channel_figure.webp)

```python
qc.channel_figure(stack, output_dir=folder, output_name="channel_figure", channels="dluc=0,struct=1")
```

## Compare the beginning, middle and end

Check for fading or movement. Set channels to the channel names and zero-based positions in the recording.

![Compare the beginning, middle and end](images/frames_figure.webp)

```python
qc.frames_figure(stack, output_dir=folder, output_name="frames_figure", channels="dluc=0,struct=1")
```

## Check cell boundaries

The integer labels define each cell. The candidates list marks uncertain cells separately so their outlines can be reviewed.

![Check cell boundaries](images/cell_overlay.webp)

```python
overlays.cell_overlay(stack, output_dir=folder, output_name="cell_overlay", labels=labels, candidates=[2])
```

## Check a region of interest

Use the polygon vertices to change the region. Coordinates are in image pixels.

![Check a region of interest](images/roi_overlay.webp)

```python
overlays.roi_overlay(stack, output_dir=folder, output_name="roi_overlay", polygons=[polygon])
```

## Compare individual traces

Each column ending in _processed supplies a trace. Change smooth_frames to adjust the displayed smoothing.

![Compare individual traces](images/trace_panel.webp)

```python
trace_tables.trace_panel(traces, output_path=str(folder / "trace_panel.png"))
```

## Inspect a tracked frame

Use frame_index to select the frame. A label identifies the tracked cell in that frame.

![Inspect a tracked frame](images/tracked.webp)

```python
tracked_cell_image(raw, labels=labels, frame_index=2, output_dir=folder, output_name="tracked")
```

## Compare cell images by cycle

Set display_range to the same lower and upper intensity for all tiles. The synthetic cells have strong signals in different cycles.

![Compare cell images by cycle](images/cells.webp)

```python
cell_image_grid(raw, labels, output_dir=folder, output_name="cells", channels=1, lut="grays", display_range=(0,1600), soft_range="hard")
```
