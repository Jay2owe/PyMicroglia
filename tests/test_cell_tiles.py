"""Moving cell crops retain raw pixels, full outlines and true missing states."""

from hashlib import sha256

import numpy as np
import tifffile

from pymicroglia.visualisation.cell_tiles import cell_tiles


def test_enlarged_cells_keep_original_pixel_values_and_missing_edges(tmp_path):
    raw_path, label_path, raw, _labels = _files(tmp_path)
    tiles = cell_tiles(raw_path, label_path, source_frame_offset=2,
                       crop_basis="own_cell", fill_tile=True,
                       display_size_px=128)
    assert tiles[0].provenance["display_resampling"] == "nearest"
    for tile in tiles:
        with tile.open_series() as view:
            enlarged = view.frame(2, 0)
        assert enlarged.shape == (128, 128)
        # Enlargement selects real source samples: no invented intensities.
        assert np.isin(enlarged[np.isfinite(enlarged)], raw[2, 0]).all()
    with tiles[0].open_series() as view:
        assert np.isnan(view.frame(2, 0)[:, 0]).all()


def _files(tmp_path):
    raw = np.stack([np.arange(30 * 40, dtype=np.uint16).reshape(30, 40)
                    + t * 1500 for t in range(12)])[:, None]
    labels = np.zeros((8, 30, 40), np.uint16)
    for t in range(8):
        if t != 3:
            labels[t, 5:7, t:t + 17] = 1  # long, moving, initially at the edge
        labels[t, 20:23, 28:31] = 2
    raw_path, label_path = tmp_path / "photons.tif", tmp_path / "labels.tif"
    tifffile.imwrite(raw_path, raw, imagej=True,
                     metadata={"axes": "TCYX", "finterval": 1800,
                               "tunit": "s", "mode": "composite"})
    tifffile.imwrite(label_path, labels, imagej=True,
                     metadata={"axes": "TYX"})
    return raw_path, label_path, raw, labels


def test_common_crop_follows_centres_and_keeps_long_cell_whole(tmp_path):
    raw_path, label_path, raw, labels = _files(tmp_path)
    raw_hash = sha256(raw_path.read_bytes()).hexdigest()
    label_hash = sha256(label_path.read_bytes()).hexdigest()
    tiles = cell_tiles(raw_path, label_path, source_frame_offset=2, light_measure="total_with_background")
    assert [one.key for one in tiles] == ["1", "2"]
    with tiles[0].open_series() as first, tiles[1].open_series() as second:
        assert first.shape == second.shape == (12, 1, 19, 19)
        image = first.frame(2, 0)
        assert np.isnan(image[:, 0]).all()
        # Every labelled pixel maps to the corresponding original photon.
        for label_t in (0, 1, 5, 7):
            photon_t = label_t + 2
            view = first.frame(photon_t, 0)
            yy, xx = np.nonzero(labels[label_t] == 1)
            cy, cx = (round(np.mean(yy)), round(np.mean(xx)))
            top, left = cy - 9, cx - 9
            assert np.array_equal(view[yy - top, xx - left], raw[photon_t, 0, yy, xx])
    assert tiles[0].unavailable_frames[5] == "tracked mask absent"
    assert set((0, 1, 10, 11)).issubset(tiles[0].unavailable_frames)
    assert tiles[0].trace[1][2] == np.sum(raw[2, 0][labels[0] == 1])
    assert sha256(raw_path.read_bytes()).hexdigest() == raw_hash
    assert sha256(label_path.read_bytes()).hexdigest() == label_hash


def test_own_cell_and_explicit_rectangle(tmp_path):
    raw_path, label_path, _raw, _labels = _files(tmp_path)
    own = cell_tiles(raw_path, label_path, source_frame_offset=2,
                     crop_basis="own_cell", crop="tight")
    with own[0].open_series() as first, own[1].open_series() as second:
        assert first.shape[-2:] == (19, 19)
        assert second.shape[-2:] == (5, 5)
    selected = cell_tiles(raw_path, label_path, source_frame_offset=2,
                          include_identities=[2])
    assert [tile.key for tile in selected] == ["2"]
    with selected[0].open_series() as view:
        assert view.shape[-2:] == (5, 5)
    exact = cell_tiles(raw_path, label_path, source_frame_offset=2,
                       crop_size_px=(23, 9))
    with exact[0].open_series() as view:
        assert view.shape[-2:] == (9, 23)
    try:
        cell_tiles(raw_path, label_path, source_frame_offset=2,
                   crop_size_px=(15, 9))
    except ValueError as error:
        assert "clips cell 1" in str(error)
    else:
        raise AssertionError("an explicit crop clipped the long cell")


def test_gap_holds_centre_but_reads_current_photon_frame(tmp_path):
    raw_path, label_path, raw, _labels = _files(tmp_path)
    tile = cell_tiles(raw_path, label_path, source_frame_offset=2)[0]
    with tile.open_series() as view:
        # Label frame 3 is absent; its location is held from label frame 2.
        gap = view.frame(5, 0)
        prior = view.frame(4, 0)
        finite = np.isfinite(gap) & np.isfinite(prior)
        assert np.array_equal(gap[finite] - prior[finite],
                              np.full(finite.sum(), 1500))
        assert gap[9, 9] == raw[5, 0, 6, 10]


def test_source_pixel_bar_survives_unlabelled_frames_without_outline(tmp_path):
    raw_path, label_path, _raw, _labels = _files(tmp_path)
    tile = cell_tiles(raw_path, label_path, source_frame_offset=2,
                      include_identities=[2], crop_basis="own_cell",
                      fill_tile=True, display_size_px=128,
                      outline=False, pixel_scale_bar=True)[0]
    assert tile.provenance["scale_bar_units"] == "source px"
    assert tile.frame_overlay is not None
    blank = np.full((128, 128, 3), 40, np.uint8)
    first = tile.frame_overlay(blank, 0)
    observed = tile.frame_overlay(blank, 2)
    for rendered in (first, observed):
        assert np.any(np.all(rendered == 255, axis=2))
        assert np.any(np.all(rendered == 0, axis=2))
        assert np.array_equal(rendered[:100], blank[:100])
    disabled = cell_tiles(raw_path, label_path, source_frame_offset=2,
                          include_identities=[2], outline=False,
                          pixel_scale_bar=False)[0]
    assert disabled.frame_overlay is None
    assert disabled.provenance["scale_bar_units"] == "none"


def test_fixed_own_cell_crop_keeps_scale_and_clamps_to_source(tmp_path):
    raw = np.full((3, 1, 20, 20), 25, np.uint16)
    labels = np.zeros((3, 20, 20), np.uint16)
    labels[0, :2, :2] = 1
    labels[1, :6, :6] = 1
    labels[2, :3, :3] = 1
    raw_path, labels_path = tmp_path / "raw.tif", tmp_path / "labels.tif"
    tifffile.imwrite(raw_path, raw, imagej=True, metadata={"axes": "TCYX"})
    tifffile.imwrite(labels_path, labels, imagej=True,
                     metadata={"axes": "TYX"})
    tile = cell_tiles(raw_path, labels_path, frame_interval_h=1,
                      crop_basis="own_cell", crop="tight", fill_tile=True,
                      display_size_px=96, frame_crop=False,
                      clamp_to_frame=True, outline=True,
                      pixel_scale_bar=True)[0]
    assert tile.provenance["frame_crop"] is False
    assert tile.provenance["clamp_to_frame"] is True
    with tile.open_series() as view:
        frames = [view.frame(index, 0) for index in range(3)]
    assert all(frame.shape == (96, 96) and np.isfinite(frame).all()
               for frame in frames)
    blank = np.full((96, 96, 3), 30, np.uint8)
    overlays = [tile.frame_overlay(blank, index) for index in range(3)]
    lengths = [np.sum(np.all(image[89] == 255, axis=1)) for image in overlays]
    assert len(set(lengths)) == 1
