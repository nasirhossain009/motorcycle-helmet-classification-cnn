import argparse
from collections import defaultdict
from pathlib import Path

import imagehash
from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def compute_hashes(folder: Path) -> dict[str, imagehash.ImageHash]:
    hashes = {}
    for f in sorted(folder.iterdir()):
        if f.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        with Image.open(f) as img:
            hashes[f.name] = imagehash.phash(img)
    return hashes


def find_duplicates(hashes: dict[str, imagehash.ImageHash]) -> dict:
    groups = defaultdict(list)
    for name, h in hashes.items():
        groups[h].append(name)
    return {h: names for h, names in groups.items() if len(names) > 1}


def main() -> None:
    parser = argparse.ArgumentParser(description="Find duplicate images by perceptual hash.")
    parser.add_argument("folder", type=Path, help="Folder containing the images to check")
    args = parser.parse_args()

    if not args.folder.is_dir():
        raise SystemExit(f"Not a folder: {args.folder}")

    hashes = compute_hashes(args.folder)
    duplicates = find_duplicates(hashes)

    print(f"Hashed {len(hashes)} images in {args.folder}")
    print(f"Duplicate groups: {len(duplicates)}")
    for names in duplicates.values():
        print("  " + ", ".join(names))


if __name__ == "__main__":
    main()