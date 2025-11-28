from PIL import Image, ImageOps
from pathlib import Path
from tqdm import tqdm   # Fortschrittsbalken

in_dir  = Path(r"D:\Dokumente\15. Semester\FCSN\data\datasets\ISIC")
out_dir = Path(r"D:\Dokumente\15. Semester\FCSN\data\datasets\ISIC_resized")

# Liste aller Bilddateien sammeln
img_files = [p for p in in_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}]

print(f"Gefundene Bilddateien: {len(img_files)}")

# Bilder verarbeiten
for p in tqdm(img_files, desc="Resizing images", unit="image"):
    
    # Zielpfad inkl. Unterordner
    relative_path = p.relative_to(in_dir)
    target_path = out_dir / relative_path
    
    # Unterordner erzeugen
    target_path.parent.mkdir(parents=True, exist_ok=True)

    # Bild laden
    img = Image.open(p).convert("RGB")

    # Bild quadratisch machen + Resize
    img = ImageOps.pad(img, (256, 256), method=Image.BICUBIC,
                       color=(0,0,0), centering=(0.5,0.5))
    
    # Immer als jpg speichern
    target_path = target_path.with_suffix(".jpg")
    img.save(target_path, quality=95)

print("Fertig! Alle Bilder wurden resized und die Ordnerstruktur wurde übernommen.")
