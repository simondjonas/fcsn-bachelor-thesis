from pathlib import Path
from PIL import Image, ImageOps
from tqdm import tqdm
import shutil

# ==== Pfade anpassen ======================================

# Basis-Ordner, unter dem die RIM-ONE-Daten liegen
base_dir = Path(r"D:\Dokumente\15. Semester\FCSN\data\datasets")

# Originalbilder (mit partitioned_randomly / training_set / test_set / normal / glaucoma ...)
in_images_root = base_dir / "RIM-ONE_DL_images"

# Original-Referenzsegmentierungen (nur "normal" und "glaucoma")
in_masks_root = base_dir / "RIM-ONE_DL_reference_segmentations"

# Zielordner für die zwei Datasets
out_disc_root = base_dir / "RIM_DISC" / "processed"
out_cup_root  = base_dir / "RIM_CUP" / "processed"

# Unterordner nach README
disc_images_root = out_disc_root / "RIM-ONE_DL_256_images"
cup_images_root  = out_cup_root  / "RIM-ONE_DL_256_images"

disc_masks_root  = out_disc_root / "RIM-ONE_DL_256_reference_segmentations"
cup_masks_root   = out_cup_root  / "RIM-ONE_DL_256_reference_segmentations"

# ==========================================================

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
TEXT_EXTS  = {".txt"}


def resize_with_padding(img: Image.Image, size=(256, 256), method=Image.BICUBIC, color=0):
    """Zentriert ein Bild in ein Quadrat und füllt mit Rand (kein Verzerren)."""
    return ImageOps.pad(
        img,
        size,
        method=method,
        color=color,
        centering=(0.5, 0.5),
    )


def compute_transform_params(width: int, height: int, target_size: int = 256):
    """
    Berechne die lineare Transformation, die wir auch für ImageOps.pad verwenden:
    1) Originalbild in ein SxS-Quadrat mit Padding einbetten (S = max(W,H))
    2) Dieses Quadrat auf target_size x target_size skalieren.

    Rückgabe: (scale, pad_x, pad_y)
    so dass:
        x' = (x + pad_x) * scale
        y' = (y + pad_y) * scale
    """
    S = max(width, height)
    pad_x = (S - width) / 2.0
    pad_y = (S - height) / 2.0
    scale = target_size / float(S)
    return scale, pad_x, pad_y


def transform_point(x, y, scale, pad_x, pad_y):
    """Transformiert einen Punkt (x,y) mit den o.g. Parametern."""
    x_new = (x + pad_x) * scale
    y_new = (y + pad_y) * scale
    return x_new, y_new


# ----------------------------------------------------------
# 1) Bilder für beide Datasets (RIM_DISC & RIM_CUP)
# ----------------------------------------------------------
def process_images():
    img_files = [p for p in in_images_root.rglob("*") if p.suffix.lower() in IMAGE_EXTS]

    print(f"[IMAGES] Gefundene Bilddateien: {len(img_files)}")

    for p in tqdm(img_files, desc="Resizing images", unit="image"):
        # Pfad relativ zum Bilder-Root (z.B. partitioned_randomly/training_set/normal/xyz.png)
        rel = p.relative_to(in_images_root)

        # Zielpfade für disc & cup
        out_paths = [
            (disc_images_root / rel),
            (cup_images_root / rel),
        ]

        # Bild laden
        img = Image.open(p).convert("RGB")
        img_resized = resize_with_padding(
            img,
            size=(256, 256),
            method=Image.BICUBIC,  # für Bilder ok
            color=(0, 0, 0),
        )

        for out_path in out_paths:
            out_path = out_path.with_suffix(".jpg")  # alles als jpg speichern
            out_path.parent.mkdir(parents=True, exist_ok=True)
            img_resized.save(out_path, quality=95)


# ----------------------------------------------------------
# 2) Masken + TXT: nach DISC / CUP trennen und resizen
# ----------------------------------------------------------
def find_corresponding_mask_image(txt_path: Path):
    """
    Versucht, zu einer TXT-Datei die passende Maskenbild-Datei
    im gleichen Ordner zu finden (gleicher Name, andere Endung).
    """
    stem = txt_path.stem  # z.B. "r1_Im069-1-Cup-T"
    parent = txt_path.parent
    for ext in IMAGE_EXTS:
        candidate = parent / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def transform_txt_file(txt_src: Path, txt_dst: Path, mask_img_path: Path):
    """
    Liest eine TXT-Datei im RIM-Format, transformiert alle Koordinaten
    gemäß derselben Geometrie wie die Masken (Padding + Scaling) und
    schreibt das Ergebnis nach txt_dst.
    """
    # Bildgröße lesen
    with Image.open(mask_img_path) as im:
        w, h = im.size

    scale, pad_x, pad_y = compute_transform_params(w, h, target_size=256)

    lines = [line.strip() for line in txt_src.read_text().splitlines()]

    # Struktur annehmen:
    # "Intersection points"
    # <Zahlen einzeln Zeile für Zeile>
    # "Ellipse parameters"
    # <5 Zahlen: cx, cy, rx, ry, angle>
    try:
        idx_ip = lines.index("Intersection points")
    except ValueError:
        # Unerwartetes Format -> einfach kopieren
        shutil.copy2(txt_src, txt_dst)
        return

    try:
        idx_ep = lines.index("Ellipse parameters")
    except ValueError:
        # Ebenfalls unerwartet -> einfach kopieren
        shutil.copy2(txt_src, txt_dst)
        return

    # Intersection points: alle Zeilen zwischen idx_ip+1 und idx_ep
    ip_values = lines[idx_ip + 1: idx_ep]
    # sollten paarweise x,y sein
    try:
        ip_numbers = [float(v) for v in ip_values]
    except ValueError:
        # falls irgendwas komisch ist: kopieren
        shutil.copy2(txt_src, txt_dst)
        return

    if len(ip_numbers) % 2 != 0:
        # ungerade Anzahl -> Formatproblem
        shutil.copy2(txt_src, txt_dst)
        return

    transformed_ip_numbers = []
    for i in range(0, len(ip_numbers), 2):
        x = ip_numbers[i]
        y = ip_numbers[i + 1]
        x_new, y_new = transform_point(x, y, scale, pad_x, pad_y)
        # Koordinaten als int runden (wie Pixelindices)
        transformed_ip_numbers.append(int(round(x_new)))
        transformed_ip_numbers.append(int(round(y_new)))

    # Ellipse parameters: alle Zeilen nach idx_ep+1
    ep_values = lines[idx_ep + 1:]
    # Erwartet: 5 Zahlen
    try:
        ep_numbers = [float(v) for v in ep_values]
    except ValueError:
        shutil.copy2(txt_src, txt_dst)
        return

    if len(ep_numbers) >= 4:
        cx, cy, rx, ry = ep_numbers[0], ep_numbers[1], ep_numbers[2], ep_numbers[3]
        angle = ep_numbers[4] if len(ep_numbers) > 4 else 0.0

        cx_new, cy_new = transform_point(cx, cy, scale, pad_x, pad_y)
        rx_new = rx * scale
        ry_new = ry * scale

        ep_transformed = [cx_new, cy_new, rx_new, ry_new, angle]
    else:
        # Unerwartet wenig Parameter -> kopieren
        shutil.copy2(txt_src, txt_dst)
        return

    # Neue Datei schreiben
    out_lines = []
    out_lines.append("Intersection points")
    for v in transformed_ip_numbers:
        out_lines.append(str(v))
    out_lines.append("Ellipse parameters")
    for i, v in enumerate(ep_transformed):
        # Winkel lassen wir als float, Radii und Center auch
        out_lines.append(str(v))

    txt_dst.write_text("\n".join(out_lines) + "\n")


def process_masks_and_txt():
    mask_and_txt_files = [p for p in in_masks_root.rglob("*")
                          if p.suffix.lower() in IMAGE_EXTS.union(TEXT_EXTS)]

    print(f"[MASKS/TXT] Gefundene Masken/Text-Dateien: {len(mask_and_txt_files)}")

    for p in tqdm(mask_and_txt_files, desc="Processing masks/txt", unit="file"):
        name_upper = p.name.upper()
        suffix = p.suffix.lower()

        # Zu welcher Task gehört die Datei? (DISC oder CUP)
        if "DISC" in name_upper:
            target_root = disc_masks_root
        elif "CUP" in name_upper:
            target_root = cup_masks_root
        else:
            # Weder DISC noch CUP im Namen -> ignorieren oder loggen
            print(f"Überspringe (kein DISC/CUP im Namen): {p}")
            continue

        # relative Struktur beibehalten (z.B. normal/xyz_DISC.png)
        rel = p.relative_to(in_masks_root)
        out_path = target_root / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Bildmaske
        if suffix in IMAGE_EXTS:
            img = Image.open(p).convert("L")
            img_resized = resize_with_padding(
                img,
                size=(256, 256),
                method=Image.NEAREST,  # wichtig für Masken
                color=0,
            )
            # als PNG speichern
            out_path = out_path.with_suffix(".png")
            img_resized.save(out_path)
        # Textdateien: Koordinaten transformieren
        elif suffix in TEXT_EXTS:
            mask_img = find_corresponding_mask_image(p)
            if mask_img is None:
                # Falls keine passende Maske gefunden wird, zur Sicherheit nur kopieren
                shutil.copy2(p, out_path)
            else:
                transform_txt_file(p, out_path, mask_img)
        else:
            continue


if __name__ == "__main__":
    print("Starte Verarbeitung des RIM-ONE DL Datensatzes...")
    process_images()
    process_masks_and_txt()
    print("Fertig! RIM_DISC und RIM_CUP wurden in 256x256 vorbereitet (inkl. TXT-Koordinaten).")
