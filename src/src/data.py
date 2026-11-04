"""Dataset loader: IDs may be arbitrary; ID != row position."""
from pathlib import Path
from .model import Asteroid

def load_asteroids(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError("Missing dataset: %s. Download candidates.txt from the reference repository." % path)
    result = {}
    for rowno, line in enumerate(path.read_text().splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 9:
            raise ValueError("Line %d: expected 9 columns, got %d" % (rowno, len(fields)))
        id_ = int(float(fields[0]))
        orbit = tuple(map(float, fields[1:7]))
        mass = float(fields[7])
        material = int(float(fields[8]))
        if not 0.0 < mass <= 1.0 or material not in (0,1,2,3):
            raise ValueError("Bad material/mass at line %d" % rowno)
        if id_ in result:
            raise ValueError("Duplicate ID %d" % id_)
        result[id_] = Asteroid(id_,orbit,mass,material)
    if not result:
        raise ValueError("Empty asteroid dataset")
    return result
