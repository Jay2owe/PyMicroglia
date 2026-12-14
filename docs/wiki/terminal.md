# Run analyses from the terminal

[Check the installation and preview a single-cell analysis](getting-started/first-analysis.md).

## Register photon images

```powershell
pymicroglia run photon_imaging `
  source="C:\path\to\bioluminescence.ome.tif" `
  videos=False `
  --claim "register the bioluminescence recording and inspect photon dynamics"
```

Check the [channel requirements](pipelines/photon-imaging.md) before using this command.
