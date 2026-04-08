from __future__ import annotations

from flex_arc.perception.objects import BBox


def bbox_contains(a: BBox, b: BBox) -> bool:
    return a[0] <= b[0] and a[1] <= b[1] and a[2] >= b[2] and a[3] >= b[3]


def bbox_adjacent(a: BBox, b: BBox) -> bool:
    vertical_touch = (a[2] == b[0] or b[2] == a[0]) and not (a[3] <= b[1] or b[3] <= a[1])
    horizontal_touch = (a[3] == b[1] or b[3] == a[1]) and not (a[2] <= b[0] or b[2] <= a[0])
    return vertical_touch or horizontal_touch


def bbox_alignment(a: BBox, b: BBox) -> list[str]:
    labels: list[str] = []
    if a[0] == b[0]:
        labels.append("top")
    if a[2] == b[2]:
        labels.append("bottom")
    if a[1] == b[1]:
        labels.append("left")
    if a[3] == b[3]:
        labels.append("right")
    ar = (a[0] + a[2]) / 2
    br = (b[0] + b[2]) / 2
    ac = (a[1] + a[3]) / 2
    bc = (b[1] + b[3]) / 2
    if ar == br:
        labels.append("row_center")
    if ac == bc:
        labels.append("col_center")
    return labels

