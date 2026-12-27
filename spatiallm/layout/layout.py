from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation as R
from spatiallm.layout.entity import Wall, Door, Window, Bbox, NORMALIZATION_PRESET


@dataclass(frozen=True)
class RejectedLayoutLine:
    line_number: int
    reason: str


class LayoutParseError(ValueError):
    def __init__(self, rejected_lines: tuple[RejectedLayoutLine, ...]):
        self.rejected_lines = rejected_lines
        first = rejected_lines[0]
        super().__init__(
            f"Rejected {len(rejected_lines)} layout lines. Line {first.line_number}: {first.reason}"
        )


_ENTITY_TYPES = {
    "wall": (Wall, 8),
    "door": (Door, 6),
    "window": (Window, 6),
    "bbox": (Bbox, 8),
}


def _parse_entity(line: str) -> Wall | Door | Window | Bbox:
    label, assignment, expression = line.partition("=")
    kind, separator, id_text = label.strip().partition("_")
    if not assignment or not separator:
        raise ValueError("expected an entity declaration")
    if kind not in _ENTITY_TYPES:
        raise ValueError("unrecognized entity type")
    try:
        entity_id = int(id_text)
    except ValueError:
        raise ValueError("entity ID must be an integer") from None

    entity_type, param_count = _ENTITY_TYPES[kind]
    constructor, opening, params_text = expression.strip().partition("(")
    if not opening or constructor.strip().lower() != kind or not params_text.endswith(")"):
        raise ValueError(f"expected a {entity_type.__name__} declaration")
    params = [param.strip() for param in params_text[:-1].split(",")]
    if len(params) != param_count or not all(params):
        raise ValueError(f"expected {param_count} {kind} parameters")
    if entity_type in (Door, Window):
        ref_type, _, wall_id = params[0].partition("_")
        if ref_type != "wall":
            raise ValueError("expected a wall reference")
        params[0] = wall_id
    try:
        return entity_type(entity_id, *params)
    except ValueError:
        raise ValueError(f"invalid {kind} parameter") from None


class Layout:
    def __init__(self, s: str = None, *, strict: bool = False):
        self.rejected_lines: tuple[RejectedLayoutLine, ...] = ()
        self.walls = []
        self.doors = []
        self.windows = []
        self.bboxes = []

        if s:
            self.from_str(s, strict=strict)

    @staticmethod
    def get_grid_size(num_bins):
        world_min, world_max = NORMALIZATION_PRESET["world"]
        return (world_max - world_min) / num_bins

    def from_str(self, s: str, *, strict: bool = False):
        """Append valid declarations and record rejected lines from this parse."""
        rejected = []
        declarations = []
        for line_number, line in enumerate(s.splitlines(), 1):
            if not line.strip():
                continue
            try:
                declarations.append((line_number, _parse_entity(line)))
            except ValueError as error:
                rejected.append(RejectedLayoutLine(line_number, str(error)))

        wall_ids = {wall.id for wall in self.walls}
        wall_ids.update(entity.id for _, entity in declarations if isinstance(entity, Wall))
        entities = {Wall: [], Door: [], Window: [], Bbox: []}
        for line_number, entity in declarations:
            if isinstance(entity, (Door, Window)) and entity.wall_id not in wall_ids:
                rejected.append(RejectedLayoutLine(line_number, f"missing wall_{entity.wall_id}"))
                continue
            entities[type(entity)].append(entity)

        self.rejected_lines = tuple(sorted(rejected, key=lambda issue: issue.line_number))
        if strict and self.rejected_lines:
            raise LayoutParseError(self.rejected_lines)
        self.walls.extend(entities[Wall])
        self.doors.extend(entities[Door])
        self.windows.extend(entities[Window])
        self.bboxes.extend(entities[Bbox])

    def to_boxes(self):
        boxes = []
        lookup = {}
        for wall in self.walls:
            # assume the walls has a thickness of 0.0 for now
            thickness = 0.0
            corner_a = np.array([wall.ax, wall.ay, wall.az])
            corner_b = np.array([wall.bx, wall.by, wall.bz])
            length = np.linalg.norm(corner_a - corner_b)
            direction = corner_b - corner_a
            angle = np.arctan2(direction[1], direction[0])
            lookup[wall.id] = {"wall": wall, "angle": angle}

            center = (corner_a + corner_b) * 0.5 + np.array([0, 0, 0.5 * wall.height])
            scale = np.array([length, thickness, wall.height])
            rotation = R.from_rotvec([0, 0, angle]).as_matrix()
            box = {
                "id": wall.id,
                "class": Wall.entity_label,
                "label": Wall.entity_label,
                "center": center,
                "rotation": rotation,
                "scale": scale,
            }
            boxes.append(box)

        for fixture in self.doors + self.windows:
            wall_id = fixture.wall_id
            wall_info = lookup.get(wall_id, None)
            if wall_info is None:
                continue

            wall = wall_info["wall"]
            angle = wall_info["angle"]
            thickness = wall.thickness

            center = np.array(
                [fixture.position_x, fixture.position_y, fixture.position_z]
            )
            scale = np.array([fixture.width, thickness, fixture.height])
            rotation = R.from_rotvec([0, 0, angle]).as_matrix()
            class_prefix = 1000 if fixture.entity_label == Door.entity_label else 2000
            box = {
                "id": fixture.id + class_prefix,
                "class": fixture.entity_label,
                "label": fixture.entity_label,
                "center": center,
                "rotation": rotation,
                "scale": scale,
            }
            boxes.append(box)

        for bbox in self.bboxes:
            center = np.array([bbox.position_x, bbox.position_y, bbox.position_z])
            scale = np.array([bbox.scale_x, bbox.scale_y, bbox.scale_z])
            rotation = R.from_rotvec([0, 0, bbox.angle_z]).as_matrix()
            class_name = bbox.class_name
            box = {
                "id": bbox.id + 3000,
                "class": Bbox.entity_label,
                "label": class_name,
                "center": center,
                "rotation": rotation,
                "scale": scale,
            }
            boxes.append(box)

        return boxes

    def get_entities(self):
        return self.walls + self.doors + self.windows + self.bboxes

    def normalize_and_discretize(self, num_bins):
        for entity in self.get_entities():
            entity.normalize_and_discretize(num_bins)

    def undiscretize_and_unnormalize(self, num_bins):
        for entity in self.get_entities():
            entity.undiscretize_and_unnormalize(num_bins)

    def translate(self, translation: np.ndarray):
        for entity in self.get_entities():
            entity.translate(translation)

    def rotate(self, angle: float):
        for entity in self.get_entities():
            entity.rotate(angle)

    def scale(self, scale: float):
        for entity in self.get_entities():
            entity.scale(scale)

    def to_language_string(self):
        entity_strings = []
        for entity in self.get_entities():
            entity_strings.append(entity.to_language_string())
        return "\n".join(entity_strings)

    def filter_empty_bboxes(self, points, num_points=100, margin=0.15):
        filtered_bboxes = []
        for bbox in self.bboxes:
            box_center = np.array([bbox.position_x, bbox.position_y, bbox.position_z])
            box_size = np.array([bbox.scale_x, bbox.scale_y, bbox.scale_z])
            rot_mat = R.from_rotvec(np.array([0, 0, bbox.angle_z])).as_matrix()

            translated_points = points - np.array(box_center)
            rotated_points = translated_points @ rot_mat.T
            box_min = -box_size / 2 - margin
            box_max = box_size / 2 + margin
            points_mask = np.all(rotated_points >= box_min, axis=1) & np.all(
                rotated_points <= box_max, axis=1
            )
            if np.sum(points_mask) > num_points:
                filtered_bboxes.append(bbox)

        self.bboxes = filtered_bboxes
        return filtered_bboxes

    @staticmethod
    def sort_entities(entities, wall_lookup=None):
        if not entities:
            return []
        sort_keys = [entity.sort_key() for entity in entities]
        sorted_idx = np.lexsort(np.stack(sort_keys).T)
        sorted_entities = [entities[i] for i in sorted_idx]
        for i, entity in enumerate(sorted_entities):
            entity.id = i
            if wall_lookup is not None and hasattr(entity, "wall_id"):
                entity.wall_id = wall_lookup[entity.wall_id]
        return sorted_entities

    def reorder_entities(
        self,
        filter_small_objects=True,
        filter_unknown=True,
        size_threshold=0.15,
    ):
        bboxes = []
        # filter invalid bboxes
        for bbox in self.bboxes:
            if filter_small_objects and (
                bbox.scale_x < size_threshold
                and bbox.scale_y < size_threshold
                and bbox.scale_z < size_threshold
            ):
                continue
            if filter_unknown and (not bbox.class_name or bbox.class_name == "unknown"):
                continue
            bboxes.append(bbox)

        wall_lookup = {}
        sorted_walls = []
        if len(self.walls) > 0:
            sort_keys = []
            for wi, wall in enumerate(self.walls):
                sort_keys.append(wall.sort_key())
            sorted_idx = np.lexsort(np.stack(sort_keys).T)
            sorted_walls = [self.walls[i] for i in sorted_idx]
            for wi, wall in enumerate(sorted_walls):
                wall_lookup[wall.id] = wi
                wall.id = wi

        sorted_doors = self.sort_entities(self.doors, wall_lookup)
        sorted_windows = self.sort_entities(self.windows, wall_lookup)
        sorted_bboxes = self.sort_entities(bboxes)

        self.walls = sorted_walls
        self.doors = sorted_doors
        self.windows = sorted_windows
        self.bboxes = sorted_bboxes
