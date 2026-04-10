# utils/vis_hausdorff.py
#this code can be deleted. The function is now implemented in evaluate_best_upto.py
import os
import numpy as np

import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.spatial.distance import directed_hausdorff


def export_hausdorff_examples(
    model,
    dataloader,
    device,
    out_dir,
    *,
    k=5,
    thr=0.5,
    max_batches=None,
):
    """
    Exportiert k niedrigste / k mittlere / k höchste Samples (nach Hausdorff)
    als PNG: Image | GT | Pred | Overlay.

    Erwartet dataloader-Batches: (image, label, name)
    """

    os.makedirs(out_dir, exist_ok=True)
    model.eval()

    def hausdorff(mask_bin: np.ndarray, pred_bin: np.ndarray) -> float:
        mask_ind = np.argwhere(mask_bin > 0)
        pred_ind = np.argwhere(pred_bin > 0)

        if mask_ind.size == 0 and pred_ind.size == 0:
            return 0.0
        if mask_ind.size == 0 or pred_ind.size == 0:
            return float("inf")

        d_m2p = directed_hausdorff(mask_ind, pred_ind)[0]
        d_p2m = directed_hausdorff(pred_ind, mask_ind)[0]
        return float(max(d_m2p, d_p2m))

    def binarize_gt(y_t: torch.Tensor) -> torch.Tensor:
        y = y_t.detach().cpu()
        # y kann (B,1,H,W) oder (B,H,W) oder (B,H,W,1) sein
        if y.ndim == 4 and y.shape[1] == 1:
            y2 = y[:, 0]
        elif y.ndim == 4 and y.shape[-1] == 1:
            y2 = y[..., 0]
        elif y.ndim == 3:
            y2 = y
        else:
            raise ValueError(f"Unerwartete GT-Form: {tuple(y.shape)}")

        # robust: falls 0/255 oder 0/1
        return (y2 > 0).to(torch.uint8)

    def predict_bin(x_t: torch.Tensor) -> torch.Tensor:
        x = x_t.to(device, dtype=torch.float32)
        with torch.no_grad():
            out = model(x)

        #if isinstance(out, dict): #nur temporär zum Debuggen
        #    print("[DBG] model output keys:", list(out.keys()))


        # --- unwrap common containers ---
        if isinstance(out, (list, tuple)):
            out = out[0]

        if isinstance(out, dict):
            # Prefer common keys
            preferred_keys = ["logit", "logits", "pred", "prediction", "mask", "out", "output"]
            tensor = None

            for k in preferred_keys:
                if k in out and torch.is_tensor(out[k]):
                    tensor = out[k]
                    break

            # Fallback: pick first tensor that looks like a segmentation output
            if tensor is None:
                for k, v in out.items():
                    if torch.is_tensor(v) and v.ndim in (3, 4):
                        tensor = v
                        break

            if tensor is None:
                raise ValueError(f"Model returned dict without tensor outputs. Keys: {list(out.keys())}")

            out = tensor

        # --- now out should be a tensor ---
        if not torch.is_tensor(out):
            raise ValueError(f"Unexpected model output type: {type(out)}")

        # robust against various output shapes
        if out.ndim == 4 and out.shape[1] == 1:
            prob = torch.sigmoid(out)[:, 0]
        elif out.ndim == 4 and out.shape[1] == 2:
            prob = torch.softmax(out, dim=1)[:, 1]
        elif out.ndim == 3:
            prob = torch.sigmoid(out)
        else:
            raise ValueError(f"Unexpected output shape after unwrapping: {tuple(out.shape)}")

        return (prob.detach().cpu() > thr).to(torch.uint8)


    def normalize_for_vis(img_np: np.ndarray) -> np.ndarray:
        mn, mx = float(img_np.min()), float(img_np.max())
        if mx > mn:
            img_np = (img_np - mn) / (mx - mn)
        return img_np

    def to_vis_image(x_one: torch.Tensor):
        """
        x_one: ein Sample. Kann sein:
          (C,H,W) oder (H,W) oder (H,W,C)
        """
        x = x_one.detach().cpu()

        if x.ndim == 2:
            img = normalize_for_vis(x.numpy())
            return img, "gray"

        if x.ndim == 3:
            # (C,H,W) oder (H,W,C)
            if x.shape[0] in (1, 3):  # wahrscheinlich (C,H,W)
                if x.shape[0] == 1:
                    img = normalize_for_vis(x[0].numpy())
                    return img, "gray"
                img = normalize_for_vis(x.permute(1, 2, 0).numpy())
                return img, None
            else:
                # wahrscheinlich (H,W,C)
                img = normalize_for_vis(x.numpy())
                return img, None

        raise ValueError(f"Unerwartete Image-Form: {tuple(x.shape)}")

    def safe_uid(uid: str) -> str:
        return str(uid).replace("/", "_").replace("\\", "_").replace(" ", "_")

    def save_panel(uid: str, img_np, img_cmap, gt_np, pred_np, hd: float, tag: str):
        fig, axs = plt.subplots(1, 4, figsize=(16, 4))

        axs[0].imshow(img_np, cmap=img_cmap); axs[0].set_title("Image"); axs[0].axis("off")
        axs[1].imshow(gt_np, cmap="gray");    axs[1].set_title("GT");    axs[1].axis("off")
        axs[2].imshow(pred_np, cmap="gray");  axs[2].set_title("Pred");  axs[2].axis("off")

        axs[3].imshow(img_np, cmap=img_cmap)
        axs[3].imshow(gt_np,  alpha=0.35, cmap="Greens")
        axs[3].imshow(pred_np,alpha=0.35, cmap="Reds")
        axs[3].set_title(f"Overlay | HD={hd:.2f}")
        axs[3].axis("off")

        fig.suptitle(f"{tag} | {uid} | HD={hd:.2f}", y=1.02)
        plt.tight_layout()

        fname = f"{tag}_HD{hd:.2f}_{safe_uid(uid)}.png"
        plt.savefig(os.path.join(out_dir, fname), dpi=200, bbox_inches="tight")
        plt.close(fig)

    # -------- Pass 1: Hausdorff sammeln --------
    scores = []  # (hd, uid)
    for b_idx, (x_t, y_t, name) in enumerate(dataloader):
        if max_batches is not None and b_idx >= max_batches:
            break

        gt_bin = binarize_gt(y_t)     # (B,H,W)
        pred_bin = predict_bin(x_t)   # (B,H,W)

        # name ist bei DataLoader normalerweise list[str] in Batchgröße
        if isinstance(name, (list, tuple)):
            names = list(name)
        else:
            # häufig ist name bereits eine Liste; fallback:
            names = [str(name)] * pred_bin.shape[0]

        B = pred_bin.shape[0]
        if len(names) != B:
            names = [f"b{b_idx:04d}_i{i:02d}" for i in range(B)]

        for i in range(B):
            uid = names[i]
            hd = hausdorff(gt_bin[i].numpy(), pred_bin[i].numpy())
            scores.append((hd, uid))

    if not scores:
        print("[HD-EXPORT] Keine Samples gesammelt. Abbruch.")
        return

    scores_sorted = sorted(scores, key=lambda t: t[0])
    n = len(scores_sorted)
    k = max(1, int(k))

    low = scores_sorted[:k]
    high = scores_sorted[-k:] if n >= k else scores_sorted[:]
    mid_center = n // 2
    mid_start = max(0, mid_center - k // 2)
    mid = scores_sorted[mid_start: mid_start + k]

    selected = {}
    for hd, uid in low:  selected[uid] = ("low", hd)
    for hd, uid in mid:  selected[uid] = ("mid", hd)
    for hd, uid in high: selected[uid] = ("high", hd)

    print(f"[HD-EXPORT] total={n} | low={len(low)} mid={len(mid)} high={len(high)}")

    # -------- Pass 2: Speichern --------
    for b_idx, (x_t, y_t, name) in enumerate(dataloader):
        if max_batches is not None and b_idx >= max_batches:
            break

        gt_bin = binarize_gt(y_t)
        pred_bin = predict_bin(x_t)

        x_cpu = x_t.detach().cpu()

        if isinstance(name, (list, tuple)):
            names = list(name)
        else:
            names = [str(name)] * pred_bin.shape[0]

        B = pred_bin.shape[0]
        if len(names) != B:
            names = [f"b{b_idx:04d}_i{i:02d}" for i in range(B)]

        for i in range(B):
            uid = names[i]
            if uid not in selected:
                continue

            tag, hd = selected[uid]

            img_np, img_cmap = to_vis_image(x_cpu[i])
            gt_np = gt_bin[i].numpy().astype(np.uint8)
            pred_np = pred_bin[i].numpy().astype(np.uint8)

            save_panel(uid, img_np, img_cmap, gt_np, pred_np, hd, tag)

    print(f"[HD-EXPORT] Saved to: {out_dir}")
