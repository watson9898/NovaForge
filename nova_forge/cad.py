"""Modelagem sólida local em mm, sem executar código fornecido pelo modelo."""
import io
import json
import math
from pathlib import Path


def _number(x, positive=False):
    if type(x) not in (int, float) or not -1e6 <= x <= 1e6 or (positive and x <= 0):
        raise ValueError(f"Medida inválida: {x}")
    return x


def _xyz(values, positive=False):
    if not isinstance(values, list) or len(values) != 3:
        raise ValueError("Informe [x,y,z].")
    return [_number(v, positive) for v in values]


def _solid(spec, depth=0):
    import trimesh as tm
    if not isinstance(spec, dict) or depth > 24:
        raise ValueError("Objeto CAD inválido ou aninhamento excessivo.")
    fields = spec.copy()
    op = fields.pop("op", None)
    at = _xyz(fields.pop("at", [0, 0, 0]))
    angles = _xyz(fields.pop("rotate", [0, 0, 0]))
    if op == "box":
        mesh = tm.creation.box(extents=_xyz(fields.pop("size", None), True))
    elif op in ("cylinder", "sphere"):
        radius = _number(fields.pop("diameter", None), True) / 2
        if op == "sphere":
            mesh = tm.creation.icosphere(subdivisions=4, radius=radius)
        else:
            height = _number(fields.pop("height", None), True)
            mesh = tm.creation.cylinder(radius=radius, height=height, sections=128)
    elif op in ("union", "difference", "intersection"):
        parts = fields.pop("parts", None)
        if not isinstance(parts, list) or len(parts) < 2:
            raise ValueError("Informe ao menos dois sólidos em parts.")
        solids = [_solid(p, depth + 1) for p in parts]
        mesh = getattr(tm.boolean, op)(solids, engine="manifold")
    else:
        raise ValueError(f"Operação CAD desconhecida: {op}")
    if fields or mesh.is_empty:
        raise ValueError(f"Campos desconhecidos: {list(fields)}" if fields else "Resultado vazio.")
    mesh.apply_transform(tm.transformations.euler_matrix(*map(math.radians, angles)))
    return mesh.apply_translation(at)


def _report(data):
    import trimesh as tm
    mesh = tm.load_mesh(io.BytesIO(data), file_type="stl")
    if mesh.is_empty or not all(math.isfinite(x) for x in mesh.bounds.flat):
        raise ValueError("STL vazio ou com coordenadas inválidas.")
    return dict(unit="mm", size=mesh.extents.tolist(), faces=len(mesh.faces),
                watertight=bool(mesh.is_watertight), winding=bool(mesh.is_winding_consistent),
                volume=float(mesh.volume) if mesh.is_volume else None,
                components=int(mesh.body_count), degenerate=int((~mesh.nondegenerate_faces()).sum()))


def inspect_stl(path):
    return _report(Path(path).read_bytes())


def build(spec, path):
    path = Path(path)
    if path.suffix.lower() != ".stl":
        raise ValueError("Destino deve terminar em .stl")
    data = _solid(spec).export(file_type="stl")
    report = _report(data)
    if report["volume"] is None or report["degenerate"]:
        raise ValueError(f"Malha rejeitada: {report}")
    with path.open("xb") as stream:
        stream.write(data)
    return report


def run(path, spec=None):
    if path.suffix.lower() != ".stl":
        raise ValueError("Use um caminho .stl")
    report = inspect_stl(path) if spec is None else build(json.loads(spec), path)
    return {"path": str(path.resolve()), **report}
