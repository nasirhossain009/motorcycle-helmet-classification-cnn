from pathlib import Path
from PIL import Image
import imagehash

folder = Path("F:/motorcycle-helmet-classification-cnn/data/raw/Helmet Wearing Image Dataset/Correct way/Correct way/Full-Face Helmet 3445") 

hashes = {}
for f in folder.glob("image[0-9]*.jpg"):
    img = Image.open(f)
    hashes[f.name] = imagehash.phash(img)   # one hash per file

print(len(hashes))