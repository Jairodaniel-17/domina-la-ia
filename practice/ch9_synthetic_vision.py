"""Classic vision and group leakage, with the standard library and synthetic data.

Usage: python practice/ch9_synthetic_vision.py [--threshold 100]
It doesn't train a model: it makes two pre-training checks visible.
"""
import argparse
from collections import deque


def components(image, threshold):
    """Areas and boxes (x0,y0,x1,y1 exclusive), four-pixel neighborhood."""
    height, width = len(image), len(image[0])
    seen, objects = set(), []
    for y in range(height):
        for x in range(width):
            if image[y][x] <= threshold or (x, y) in seen:
                continue
            queue, points = deque([(x, y)]), []
            seen.add((x, y))
            while queue:
                px, py = queue.popleft()
                points.append((px, py))
                for nx, ny in ((px-1, py), (px+1, py), (px, py-1), (px, py+1)):
                    if (0 <= nx < width and 0 <= ny < height
                            and (nx, ny) not in seen
                            and image[ny][nx] > threshold):
                        seen.add((nx, ny))
                        queue.append((nx, ny))
            xs, ys = zip(*points)
            objects.append({"area": len(points),
                            "box": (min(xs), min(ys), max(xs)+1, max(ys)+1)})
    return objects


def scene():
    image = [[20]*16 for _ in range(12)]
    for y in range(2, 5):
        for x in range(2, 6):
            image[y][x] = 200
    for y in range(6, 10):
        for x in range(10, 13):
            image[y][x] = 240
    image[0][15] = 255  # dust: a one-pixel component
    return image


def groups(split):
    return {row["part"] for row in split}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--threshold", type=int, default=100)
    args = ap.parse_args()
    if not 0 <= args.threshold <= 255:
        ap.error("the threshold must be between 0 and 255")
    rows = [{"part": part, "photo": photo}
            for part in range(12) for photo in range(10)]
    train_rows = [r for r in rows if r["photo"] < 8]
    test_rows = [r for r in rows if r["photo"] >= 8]
    train = [r for r in rows if r["part"] < 8]
    valid = [r for r in rows if 8 <= r["part"] < 10]
    test = [r for r in rows if r["part"] >= 10]
    leak = groups(train_rows) & groups(test_rows)
    assert len(leak) == 12
    assert not (groups(train) & groups(valid))
    assert not (groups(train) & groups(test))
    assert not (groups(valid) & groups(test))
    objects = [o for o in components(scene(), args.threshold) if o["area"] >= 4]
    assert len(components([[0, 0], [0, 0]], 100)) == 0
    assert components([[200]], 100)[0]["area"] == 1
    if args.threshold == 100:
        assert objects == [{"area": 12, "box": (2, 2, 6, 5)},
                           {"area": 12, "box": (10, 6, 13, 10)}]
    if args.threshold == 220:
        assert objects == [{"area": 12, "box": (10, 6, 13, 10)}]
    print("Groups shared in the split by photos:", len(leak))
    print("Train/valid/test groups:", len(groups(train)), len(groups(valid)), len(groups(test)))
    print("Objects after the area filter:", objects)
    print("Synthetic checks: OK. This does not demonstrate accuracy on real images.")


if __name__ == "__main__":
    main()
