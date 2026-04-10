import os
import numpy as np
import nibabel as nib
import sys

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

try    : from utils import Resize
except : from .utils import Resize

def normalize_slice(img: np.ndarray) -> np.ndarray:
    img = img.astype(np.float32)

    if img.ndim == 2:
        mean = img.mean()
        std = img.std()
        if std < 1e-8:
            return np.zeros_like(img, dtype=np.float32)
        return (img - mean) / std

    elif img.ndim == 3:
        out = np.zeros_like(img, dtype=np.float32)
        for c in range(img.shape[-1]):
            channel = img[:, :, c]
            mean = channel.mean()
            std = channel.std()
            if std < 1e-8:
                out[:, :, c] = 0
            else:
                out[:, :, c] = (channel - mean) / std
        return out

    else:
        raise ValueError(f"Unexpected img shape in normalize_slice: {img.shape}")

def preprocess_case(image_path, label_path, output_dir, case_name, keep_only_labeled=True):
    os.makedirs(os.path.join(output_dir, case_name), exist_ok=True)

    img_nii = nib.load(image_path)
    lbl_nii = nib.load(label_path)

    image = img_nii.get_fdata()
    label = lbl_nii.get_fdata()
    
    if image.ndim == 4 and label.ndim == 3:
        if image.shape[:3] != label.shape:
            raise ValueError(f"Shape mismatch at {case_name}: image {image.shape}, label {label.shape}")
    elif image.ndim == 3 and label.ndim == 3:
        if image.shape != label.shape:
            raise ValueError(f"Shape mismatch at {case_name}: image {image.shape}, label {label.shape}")
    else:
        raise ValueError(f"Unexpected shapes at {case_name}: image {image.shape}, label {label.shape}")

    # Erwartet: (H, W, Z)
    num_slices = image.shape[2]

    saved = 0
    for z in range(num_slices):
        lbl_slice = label[:, :, z].astype(np.float32)

        if image.ndim == 4:
            img_slice = image[:, :, z, :].astype(np.float32)  # (H, W, 2)
        else:
            img_slice = image[:, :, z].astype(np.float32)     # (H, W)

        # Nur Slices mit Annotation behalten
        if keep_only_labeled and np.max(lbl_slice) == 0:
            continue

        # Normalisierung
        img_slice = normalize_slice(img_slice)

        resize = Resize(256)
        img_slice, lbl_slice = resize((img_slice, lbl_slice))

        assert img_slice.shape == (256, 256) or img_slice.shape == (256,256,2)
        assert lbl_slice.shape == (256, 256)

        if(img_slice.ndim == 3):
            img_slice = img_slice.transpose(2, 0, 1)   # (2, H, W)
        elif(img_slice.ndim == 2):
            img_slice = np.expand_dims(img_slice, axis=0)
        else:
            raise ValueError(f"Unexpected img shape at {case_name} in preprocess_case: {img_slice.shape}")
        sample = np.concatenate([img_slice, lbl_slice[np.newaxis, ...]], axis=0).astype(np.float32)

        assert sample.shape == (2,256,256) or sample.shape == (3,256,256)

        image_out = os.path.join(output_dir, f"{case_name}", f"{case_name}_slice_{z:03d}.npy")

        np.save(image_out, sample)

        saved += 1

    print(f"{case_name}: {saved} Slices gespeichert")

def preprocess_dataset(images_dir, labels_dir, output_dir):
    image_files = sorted([f for f in os.listdir(images_dir) if f.endswith(".nii.gz") and not f.startswith("._")])

    for image_file in image_files:
        case_name = image_file.replace(".nii.gz", "")
        image_path = os.path.join(images_dir, image_file)
        label_path = os.path.join(labels_dir, image_file)

        if not os.path.exists(label_path):
            print(f"Keine Maske gefunden für {case_name}, übersprungen")
            continue

        preprocess_case(image_path, label_path, output_dir, case_name)


# Beispiel:
# preprocess_dataset(
#     images_dir="Task05_Prostate/imagesTr",
#     labels_dir="Task05_Prostate/labelsTr",
#     output_dir="processed_prostate"
# )

def main():
    base_dir = os.path.join(r"D:\Dokumente\15.Semester\Bachelorarbeit\FCSN\data\datasets\Task05_Prostate")
    os.makedirs(r"D:\Dokumente\15.Semester\Bachelorarbeit\FCSN\data\datasets\PROSTATE", exist_ok=True)
    preprocess_dataset(
        images_dir=os.path.join(base_dir, "imagesTr"),
        labels_dir=os.path.join(base_dir, "labelsTr"),
        output_dir=os.path.join(r"D:\Dokumente\15.Semester\Bachelorarbeit\FCSN\data\datasets\PROSTATE")
    )

def main2(link):
    base_dir = os.path.join(r"D:\Dokumente\15.Semester\Bachelorarbeit\FCSN\data\datasets\PROSTATE")
    sample = np.load(f"{base_dir}\{link}")

    print(sample.shape)        # sollte (3, 256, 256) sein
    print(sample.dtype)        # float32
    print(np.unique(sample[2]))  # Labelwerte

    fig, axs = plt.subplots(1, 3, figsize=(16, 4))

    axs[0].imshow(sample[0], cmap="gray")
    axs[0].set_title("Image")
    axs[0].axis("off")

    axs[1].imshow(sample[1], cmap="gray")
    axs[1].set_title("Image2")
    axs[1].axis("off")

    axs[2].imshow(sample[2])
    axs[2].set_title("Label")
    axs[2].axis("off")

    plt.show()

if __name__=="__main__" :
    list = ["prostate_39\prostate_39_slice_006.npy","prostate_21\prostate_21_slice_010.npy","prostate_14\prostate_14_slice_012.npy","prostate_14\prostate_14_slice_004.npy"]
    import matplotlib.pyplot as plt
    for link in list:
        main2(link)