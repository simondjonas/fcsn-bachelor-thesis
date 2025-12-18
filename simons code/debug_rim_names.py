from pathlib import Path
import re
from collections import Counter

def stem(p): return Path(p).stem

def norm_basic(s):
    # lower, remove common separators
    s = s.lower()
    s = re.sub(r'[\s\-_]+', '', s)
    return s

def only_digits(s):
    d = re.findall(r'\d+', s)
    return ''.join(d)

img_dir = Path("/scratch/tmp/s_jona03/RIM_CUP/processed/RIM-ONE_DL_256_images/partitioned_randomly")
msk_dir = Path("/scratch/tmp/s_jona03/RIM_CUP/processed/RIM-ONE_DL_256_reference_segmentations")

imgs = sorted([p for p in img_dir.rglob("*") if p.suffix.lower() in [".jpg", ".jpeg", ".png"]])
msks = sorted([p for p in msk_dir.rglob("*.png")])

img_stems = [stem(p) for p in imgs]
msk_stems = [stem(p) for p in msks]

set_img = set(img_stems)
set_msk = set(msk_stems)

print("imgs:", len(imgs), "masks:", len(msks))
print("intersection raw:", len(set_img & set_msk))

# basic normalization
set_img_n = set(map(norm_basic, img_stems))
set_msk_n = set(map(norm_basic, msk_stems))
print("intersection norm_basic:", len(set_img_n & set_msk_n))

# digits-only heuristic
img_d = [only_digits(s) for s in img_stems]
msk_d = [only_digits(s) for s in msk_stems]
set_img_d = set(img_d) - {""}
set_msk_d = set(msk_d) - {""}
print("intersection digits:", len(set_img_d & set_msk_d))

# show a few examples
print("\nExamples (first 10):")
for p in imgs[:10]:
    print("IMG:", p.name)
for p in msks[:10]:
    print("MSK:", p.name)

# digit pattern stats
c_img = Counter([len(only_digits(s)) for s in img_stems])
c_msk = Counter([len(only_digits(s)) for s in msk_stems])
print("\nDigit-length distribution IMG:", c_img.most_common(5))
print("Digit-length distribution MSK:", c_msk.most_common(5))
