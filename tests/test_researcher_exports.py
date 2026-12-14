"""Examples of the public tabular export contract."""
import pandas as pd


def test_result_export(tmp_path):
    from pymicroglia import Batch
    from types import SimpleNamespace
    result = Batch.__new__(Batch)
    result.recordings = [SimpleNamespace(name="sample1", stages=[])]
    result.factors_for = lambda name: {"condition": "control"}
    assert result.to_dataframe().recording.tolist() == ["sample1"]
    path = tmp_path / "results.csv"
    result.to_csv(path)
    frame = result.to_dataframe()
    saved = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert list(saved.columns) == list(frame.columns)
    assert saved.values.tolist() == frame.fillna("").astype(str).values.tolist()
    assert result.to_dataframe() is not frame


def test_offline_tutorial(tmp_path, monkeypatch):
    from pathlib import Path
    guide = Path(__file__).resolve().parents[1] / "docs/wiki/api-reference.md"
    text = guide.read_text(encoding="utf8").split("## Practice with synthetic data", 1)[1]
    example = text.split("```python", 1)[1].split("```", 1)[0]
    monkeypatch.chdir(tmp_path)
    namespace = {}
    exec(example, namespace)
    assert not list(tmp_path.iterdir())
    corrected = namespace["corrected"]
    raw = namespace["raw"]
    assert (raw[0], corrected[0], corrected[12]) == (32, 25, 15)


def test_automated_workflow(tmp_path, monkeypatch):
    from pathlib import Path
    import pytest

    guide = Path(__file__).resolve().parents[1] / 'docs/wiki/api-reference.md'
    section = guide.read_text(encoding="utf8").split('## Estimate a period from cell images', 1)[1]
    code = section.split("```python", 1)[1].split("```", 1)[0]
    monkeypatch.chdir(tmp_path)
    ns = {}
    exec(code, ns)
    csv, = tmp_path.glob("*.csv")
    expected = ns["df"]
    pd.testing.assert_frame_equal(pd.read_csv(csv).fillna(""), expected.fillna(""), check_dtype=False)
    with pytest.raises(FileExistsError):
        exec(code, ns)

    assert ns["fit"].period_hours == pytest.approx(24, abs=0.3)

    with pytest.raises(ValueError, match="outside"):
        ns["mg"].run_cell_period_pipeline(ns["frames"], ns["cell"], ns["cell"], hours=range(48))
