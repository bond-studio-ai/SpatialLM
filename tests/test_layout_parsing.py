import unittest

import numpy as np

from spatiallm import Layout, LayoutParseError, RejectedLayoutLine


WALL = "wall_7=Wall(0,0,0,10,0,0,3,0.2)"
DOOR = "door_0=Door(wall_7,3,0,1,1,2)"
WINDOW = "window_0=Window(wall_7,7,0,2,2,1)"


class LayoutParsingTest(unittest.TestCase):
    def test_fixture_geometry_is_independent_of_wall_declaration_order(self):
        regular = Layout("\n".join([WALL, DOOR, WINDOW]), strict=True)
        reordered = Layout("\n".join([DOOR, WINDOW, WALL]), strict=True)

        self.assertEqual(reordered.to_language_string(), regular.to_language_string())
        boxes = reordered.to_boxes()
        self.assertEqual([box["class"] for box in boxes], ["wall", "door", "window"])
        np.testing.assert_allclose(boxes[1]["center"], [3, 0, 1])
        np.testing.assert_allclose(boxes[2]["scale"], [2, 0.2, 1])

    def test_tolerant_parse_retains_geometry_and_reports_rejected_lines(self):
        valid_box = "bbox_0=Bbox(chair,5,2,0,0.2,1,1,1)"
        source = f"\n{DOOR.replace('wall_7', 'wall_8')}\nwall_1=Wall(1)\n{WALL}\n{valid_box}\n"
        layout = Layout(source)

        self.assertEqual([wall.id for wall in layout.walls], [7])
        self.assertEqual([box.class_name for box in layout.bboxes], ["chair"])
        self.assertEqual(layout.doors, [])
        self.assertEqual(
            layout.rejected_lines,
            (RejectedLayoutLine(2, "missing wall_8"), RejectedLayoutLine(3, "expected 8 wall parameters")),
        )

    def test_strict_failure_does_not_append_partial_geometry(self):
        layout = Layout(WALL)
        with self.assertRaises(LayoutParseError) as failure:
            layout.from_str(f"{DOOR}\nwindow_0=Window(wall_7,foo,0,2,2,1)", strict=True)

        self.assertEqual(failure.exception.rejected_lines, (RejectedLayoutLine(2, "invalid window parameter"),))
        self.assertEqual(layout.doors, [])
        self.assertEqual(len(layout.walls), 1)
        layout.from_str(DOOR, strict=True)
        self.assertEqual(len(layout.doors), 1)
        self.assertEqual(layout.rejected_lines, ())


if __name__ == "__main__":
    unittest.main()
