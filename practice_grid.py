from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / 'tests'))
from test_cell_image_grid import _recording
from pymicroglia.visualisation.cell_image_grid import cell_image_grid
from pymicroglia.visualisation.overlays import tracked_cell_image
folder = Path("cell_practice").resolve()
folder.mkdir(exist_ok=True)
raw, labels = _recording(folder)
cell_image_grid(raw, labels, output_dir=folder, output_name="cells", channels=1, lut="grays", display_range=(0,1600), soft_range="hard")
tracked_cell_image(raw, labels=labels, frame_index=2, output_dir=folder, output_name="tracked")
