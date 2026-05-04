import fcntl
import os
import csv
import torch
from tqdm import tqdm
from argparse import ArgumentParser

from data.dataLoader import MakeDataLoader
from visualisation.Visualization2 import visualisation

from model.FFTNet import FFTNet
from model.FFTNet import FFTNet_DSNT
from model.FFTNet import FFTNet_JSD
from model.UNet import UNet
from model.DeepLab import DeepLab 
from model.NonLocal import NonLocal
from model.TRANS import TRANS 

from scipy.spatial.distance import directed_hausdorff
import numpy as np
#from visualisation.vis_hausdorff import export_hausdorff_examples

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import datetime

print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("torch:", torch.__version__)
print("torch.version.cuda:", torch.version.cuda)
print("torch.cuda.is_available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))

@torch.no_grad()
def validStep(x, y, net):
    """
    Performs a forward pass of the network during evaluation without computing gradients.

    This function mirrors the interface of the training step but skips loss computation.
    It returns the raw logits of the network, which are later used for metric evaluation
    (e.g., Dice score) in image space.

    Args:
        x: Input tensor (image batch)
        y: Ground truth labels (unused here, kept for interface consistency)
        net: Neural network model

    Returns:
        None: Placeholder for loss (not computed during evaluation)
        outputs["logit"]: Raw network predictions (logits)
    """
    if hasattr(net, "DSNT_Scale"):
        print(f"net device: {next(net.parameters()).device}")#debug
        print(f"DSNT_Scale device: {net.DSNT_Scale.device}")#debug
    if hasattr(net, "x"):
        print(f"x device: {net.x.device}")#debug
    if hasattr(net, "pos"):
        print(f"pos device: {net.pos.device}")#debug
    outputs = net(x)
    #loss = net.getLoss(outputs, y)
    return None, outputs["logit"]


def getMetric(pred, mask):
    """
    Computes segmentation evaluation metrics between a predicted mask and the ground truth.

    This function calculates:
    - Dice coefficient (overlap-based metric for binary segmentation)
    - Hausdorff distance (boundary-based metric)

    Implementation details:
    - Dice is computed on flattened tensors using a numerically stable formulation.
    - For Hausdorff distance, the coordinates of non-zero pixels in both prediction
      and ground truth are extracted and compared using the directed Hausdorff distance.
    - The final Hausdorff distance is the maximum of both directions (symmetric Hausdorff).

    Edge cases:
    - If both prediction and mask are empty, Hausdorff distance is defined as 0.
    - If only one of them is empty, a large default value (image diagonal: 256 * sqrt(2))
      is returned to penalize the mismatch.

    Args:
        pred: Predicted binary mask (tensor)
        mask: Ground truth binary mask (tensor)

    Returns:
        dict: {
            "dice": Dice coefficient (float),
            "haus": Hausdorff distance (float)
        }
    """
    # Dice (binary)
    dice_score_fn = lambda pred, mask: torch.sum(pred[mask == 1]) * 2.0 / (torch.sum(pred) + torch.sum(mask) + 1e-8)
    dice = np.array(dice_score_fn(pred.view(-1), mask.view(-1)).detach().cpu())

    mask_ind = np.nonzero(mask.detach().cpu().numpy())
    mask_ind = np.stack(mask_ind, axis=1)

    pred_ind = np.nonzero(pred.detach().cpu().numpy())
    pred_ind = np.stack(pred_ind, axis=1)

    if len(mask_ind) == 0 or len(pred_ind) == 0:
        if len(mask_ind) == 0 and len(pred_ind) == 0:
            hausdorff = 0.0
        else:
            hausdorff = 256 * np.sqrt(2)
    else:
        hausdorff_m2p = directed_hausdorff(mask_ind, pred_ind)[0]
        hausdorff_p2m = directed_hausdorff(pred_ind, mask_ind)[0]
        hausdorff = float(max(hausdorff_m2p, hausdorff_p2m))

    return {"dice": float(dice), "haus": float(hausdorff)}


@torch.no_grad()
def evaluate(net, dataloader, vis, config):
    dice_sum = 0.0
    haus_sum = 0.0
    haus_list = []
    net.eval()

    # ---- Beispiel-Export (einfach deaktivierbar) ----
    EXPORT_EXAMPLES = bool(config.get("saveExamples", False))   # <- auf False setzen, oder Block später entfernen
    EX_K = 5                 # low/mid/high jeweils 5 Bilder
    examples = []            # sammelt (haus, name, img_np, mask_np, pred_np, cmap)


    DEBUG_EVAL = True #nur zum Debuggen
    print("len(dataloader.dataset):") #nur zum Debuggen
    print(len(dataloader.dataset)) #nur zum Debuggen
    flag = False #nur zum Debuggen
    device = next(net.parameters()).device

    for batch_idx, (x, y, name) in enumerate(tqdm(dataloader)): #for (x, y, name) in tqdm(dataloader):, Rest nur zum Debuggen
        if batch_idx == 0:  # nur einmal ausgeben
            print("x.min:", x.min().item())
            print("x.max:", x.max().item())
            print("x.mean:", x.mean().item())
            print("x.std:", x.std().item())
            for c in range(x.shape[1]):
                print(f"channel {c}: min={x[:,c].min().item():.3f}, max={x[:,c].max().item():.3f}")


        _, logit = validStep(
            x.to(device, dtype=torch.float32),
            y.to(device, dtype=torch.float32),
            net
        )

        logit = logit.detach().cpu().squeeze()
        target = y.detach().cpu().squeeze()

        # FFT Modelle: Polygon aus FFTs / Ziel als Polygon aus Kontur
        if "FFT" in config["model"]:
            pred = vis.draw_polygon(vis.get_contour(vis.pad_FFTs(logit))).type(torch.long)
            mask = vis.draw_polygon(vis.get_contour(target)).type(torch.long)
        else:
            # (für Nicht-FFT – hier eigentlich nicht nötig)
            pred = logit.argmax(0).type(torch.long)
            mask = target.type(torch.long)

        if(flag): #nur zum Debuggen
            print("pred.sum():") #nur zum Debuggen
            print(pred.sum()) #nur zum Debuggen
            flag = False #nur zum Debuggen
            print(
                f"[DEBUG] pred.sum(): {pred.sum().item()}, "
                f"unique pred values: {torch.unique(pred)}"
            ) #nur zum Debuggen

        if DEBUG_EVAL and batch_idx in (0, 10): #ab hier nur zum Debuggen
            print(
                f"[DBG] batch={batch_idx} "
                f"pred.sum={int(pred.sum())} "
                f"mask.sum={int(mask.sum())}"
            ) 
        
        metrics = getMetric(pred, mask)
        dice_sum += metrics["dice"]
        haus_sum += metrics["haus"]
        haus_list.append(metrics["haus"])

        # ---- Beispiele sammeln (Batchsize=1) ----
        if EXPORT_EXAMPLES:
            # name kommt als list/tuple mit einem Element oder direkt als string
            if isinstance(name, (list, tuple)):
                name_str = str(name[0])
            else:
                name_str = str(name)

            # Image für Anzeige: x ist (1,C,H,W)
            img = x.detach().cpu().squeeze(0)  # (C,H,W)
            if img.ndim == 3 and img.shape[0] in (1, 3):
                if img.shape[0] == 1:
                    img_np = img[0].numpy()
                    cmap = "gray"
                else:
                    img_np = img.permute(1, 2, 0).numpy()
                    cmap = None
            else:
                img_np = img.numpy()
                cmap = "gray"

            # Normalisieren für Darstellung
            mn, mx = float(np.min(img_np)), float(np.max(img_np))
            if mx > mn:
                img_np = (img_np - mn) / (mx - mn)

            pred_np = pred.detach().cpu().numpy().astype(np.uint8)
            mask_np = mask.detach().cpu().numpy().astype(np.uint8)
            haus_val = float(metrics["haus"])

            examples.append((haus_val, name_str, img_np, mask_np, pred_np, cmap))

    dice = round(dice_sum / len(dataloader), 3)
    haus = round(haus_sum / len(dataloader), 3)
    haus_list.sort()
    n = len(haus_list)
    print(f"Anzahl der Hausdorff-Werte: {n}")
    if n % 2 == 0:
        median = (haus_list[n//2 - 1] + haus_list[n//2]) / 2
    else:
        median = haus_list[n//2]
    print(f"Hausdorff-Median: {median}")
    median = round(median, 3)

    # ---- Beispiele speichern ----
    if EXPORT_EXAMPLES and len(examples) > 0:
        task = config.get("task", "UNKNOWN_TASK")
        fold = config.get("fold", "0")
        model_name = config.get("model", "UNKNOWN_MODEL")
        epoch = config.get("epoch")

        vis_path = config.get("vis_path")

        out_dir = os.path.join(vis_path, task, model_name, f"fold{fold}", f"epoch{epoch}")
        os.makedirs(out_dir, exist_ok=True)

        examples.sort(key=lambda t: t[0])
        n = len(examples)
        k = min(EX_K, n)

        low = examples[:k]
        high = examples[-k:] if n >= k else examples[:]
        mid_center = n // 2
        mid_start = max(0, mid_center - k // 2)
        mid = examples[mid_start: mid_start + k]

        def save_set(tag, items):
            for (haus_val, name_str, img_np, mask_np, pred_np, cmap) in items:
                fig, axs = plt.subplots(1, 4, figsize=(16, 4))
                axs[0].imshow(img_np, cmap=cmap); axs[0].set_title("Image"); axs[0].axis("off")
                axs[1].imshow(mask_np, cmap="gray"); axs[1].set_title("GT"); axs[1].axis("off")
                axs[2].imshow(pred_np, cmap="gray"); axs[2].set_title("Pred"); axs[2].axis("off")
                axs[3].imshow(img_np, cmap=cmap)
                axs[3].imshow(mask_np, alpha=0.35, cmap="Greens")
                axs[3].imshow(pred_np, alpha=0.35, cmap="Reds")
                axs[3].set_title(f"Overlay | HD={haus_val:.2f}"); axs[3].axis("off")

                fig.suptitle(f"{tag} | {name_str} | HD={haus_val:.2f} | epoch={epoch}", y=1.02)
                plt.tight_layout()

                safe = name_str.replace("/", "_").replace("\\", "_").replace(" ", "_")
                fname = f"{tag}_HD{haus_val:.2f}_{safe}.png"
                plt.savefig(os.path.join(out_dir, fname), dpi=200, bbox_inches="tight")
                plt.close(fig)

        save_set("low", low)
        save_set("mid", mid)
        save_set("high", high)

        print(f"[EXPORT] saved low/mid/high examples to: {out_dir}")
    return dice, haus, median


def build_valid_loader(dataPath, task, inputSize, fold, codeSize, cpuN, augType="aug0"):
    return MakeDataLoader(
        f"{dataPath}/{task}/processed",
        inputSize=inputSize,
        task=task,
        mode="valid",
        fold=int(fold),
        maskType=("fourier", codeSize),
        batchN=1,
        cpuN=cpuN,
        augType=augType
    )


def setup_experiment_dirs(args, save_config=True):
    """
    Erstellt einen eindeutigen Run-Ordner mit Unterordnern für csv und vis.

    Erwartet:
        args.outputPath   -> Basisordner, z. B. "results"

    Gibt zurück:
        csv_path, vis_path
    """

    base_dir = args.outputPath

    job_id = os.environ.get("SLURM_JOB_ID")
    array_job_id = os.environ.get("SLURM_ARRAY_JOB_ID")
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    if array_job_id is not None:
        run_name = f"job{array_job_id}"
    elif job_id is not None:
        run_name = f"job{job_id}"
    else:
        run_name = "local"

    run_dir = os.path.join(base_dir, run_name)

    csv_path = os.path.join(run_dir, "csv")
    vis_path = os.path.join(run_dir, "vis")

    os.makedirs(csv_path, exist_ok=True)
    if (args.saveExamples):
        os.makedirs(vis_path, exist_ok=True)

    if save_config:
        config_path = os.path.join(run_dir, "config.txt")
        with open(config_path, "a", encoding="utf-8") as f:
            f.write(f"timestamp: {timestamp}\n")
            f.write(f"slurm_job_id: {job_id}\n")
            if(array_job_id is not None):
                f.write(f"slurm_array_job_id: {array_job_id}\n")
            for k, v in vars(args).items():
                f.write(f"{k}: {v}\n")
            f.write("===================\n")

    return csv_path, vis_path


def main():
    ap = ArgumentParser()
    ap.add_argument("--task", default="ISIC")
    ap.add_argument("--dataPath", default="/scratch/tmp/s_jona03")
    ap.add_argument("--ckptPath", default="/scratch/tmp/s_jona03/ckpt")
    ap.add_argument("--encoderName", default="ResNet50")
    ap.add_argument("--learnSize", type=int, default=21)
    ap.add_argument("--codeSize", type=int, default=71)
    ap.add_argument("--inputSize", type=int, default=256)
    ap.add_argument("--fold", default="0")
    ap.add_argument("--cpuN", type=int, default=4)
    ap.add_argument("--gpu", 
                    action="store_true", 
                    help="Enable GPU usage, if available. GPU usage is enabled by default, so you don't have to use this flag."
                    "Note: Not using GPU has not been thoroughly tested and may lead to unexpected errors."
                    )
    ap.add_argument("--no-gpu", 
                    action="store_false", 
                    dest="gpu", 
                    help="Disable GPU usage. By default, the program uses the GPU if available; this flag forces "
                    "execution on the CPU. Note: This option has not been thoroughly tested and may lead to unexpected errors."
                    )
    ap.set_defaults(gpu=True)
    ap.add_argument(
        "--saveExamples",
        action="store_true",
        help=(
            "Beispielbilder speichern. Pro Fold und Evaluationslauf werden die 5 besten, "
            "5 schlechtesten und 5 durchschnittlichen Bilder basierend auf dem "
            "Hausdorff-Abstand gespeichert."
        )
    )
    ap.add_argument("--outputPath", default="/scratch/tmp/s_jona03/outputs")
    ap.add_argument(
    "--no-coord",
    action="store_false",
    dest="coord",
    help="Disable coordinate channels. By default, the network uses CoordConv-style inputs "
         "by augmenting the image with normalized x and y coordinate channels (resulting in 5 input channels). "
         "Using this flag indicates that the evaluated net has a standard 3-channel input without explicit spatial information. "
         "This flag does not change the evaluation. It's only purpose is to present this information in config.txt"
         "This option is only applicable to FFTNet, FFTDSNTNet, and FFTJSDNet. "
         "All other networks do not use coordinate channels by default."
    )
    ap.set_defaults(coord=True)
    ap.add_argument("--model", type=str, default="FFTNet", help = "FFTNet | FFTDSNTNet | UNet | DeepLab | NonLocal | TRANS | FFTJSDNet" )
    ap.add_argument("--lossType", type=str, default="dice", help = "dice | lovasz")
    ap.add_argument("--modelName", type=str, default="standard")
    args = ap.parse_args()

    device = "cuda" if (args.gpu and torch.cuda.is_available()) else "cpu"
    print(f"Device: {device}")

    csv_path, vis_path = setup_experiment_dirs(args, save_config=True)

    # Gemeinsame Objekte
    vis = visualisation(args.learnSize, args.codeSize, args.inputSize)
    valid_loader = build_valid_loader(args.dataPath, args.task, args.inputSize, args.fold, args.codeSize, args.cpuN)

    # Checkpoints die ausgewertet werden sollen
    epochs = [100, 200, 300, 400]

    def run_model(model_name, fold, task, saveExamples = False):
        # Modell bauen
        if model_name == "FFTNet":
            net = FFTNet.NETS(args.encoderName, args.inputSize, args.learnSize)
        elif model_name == "FFTDSNTNet":
            cov = 0.005 #cov is not used in evaluation, but to be save we use the same value we used during training
            net = FFTNet_DSNT.NETS(args.encoderName, args.inputSize, args.learnSize, cov=cov)
        elif model_name == "FFTJSDNet":
            cov = 0.005
            net = FFTNet_JSD.NETS(args.encoderName, args.inputSize, args.learnSize, cov=cov)
        elif model_name == "UNet":
            net = UNet.NETS(modelName = model_name, lossType = args.lossType)
        
        elif model_name == "DeepLab":
            net = DeepLab.NETS(modelName = model_name, encoderName = "resnet50", lossType = args.lossType, outputStride = 8)
        
        elif model_name == "NonLocal":
            net = NonLocal.NETS()
        
        elif model_name == "TRANS":
            net = TRANS.NETS()  
        else:
            raise ValueError(model_name)

        net = net.to(device)

        #out_dir = os.path.join("vis", task, model_name, f"fold{fold}")
        #export_hausdorff_examples(
        #    model=net,
        #    dataloader=valid_loader,
        #    device=device,
        #    out_dir=out_dir,
        #    k=5,
        #    thr=0.5
        #)

        # DSNT: initialize_Scale braucht einen valid-loader (wie in deinem Notebook)
        if model_name == "FFTDSNTNet":
            temp_loader = build_valid_loader(args.dataPath, args.task, args.inputSize, args.fold, args.codeSize, args.cpuN)
            net.initialize_Scale(temp_loader)
            print("Device von DSNT_Scale:", net.DSNT_Scale.device)#debug

        if "FFT" in model_name : 
            ckpt_dir = f"{args.ckptPath}/{args.task}/{model_name}/{args.encoderName}_{args.learnSize}/{args.fold}"
        else                   : 
            ckpt_dir = f"{args.ckptPath}/{args.task}/{model_name}/{args.modelName}/{args.fold}"
        print(f"\n=== {model_name} ===")
        print(f"ckpt_dir: {ckpt_dir}")

        rows = []
        for ep in epochs:
            ckpt_path = os.path.join(ckpt_dir, f"best_upto_{ep}.pth")
            if not os.path.exists(ckpt_path):
                print(f"[WARN] fehlt: {ckpt_path}")
                continue

            print("Loading:", ckpt_path) #nur zum Debuggen
            state = torch.load(ckpt_path, map_location=device)

            print("first key:", next(iter(state.keys()))) #nur zum Debuggen
            total = 0.0 #nur zum Debuggen
            for v in state.values(): #nur zum Debuggen
                total += float(v.float().sum()) #nur zum Debuggen
            print(ep, "sum(state_dict) =", total) #nur zum Debuggen

            DEBUG = True #ab hier alles zum Debuggen

            if DEBUG:
                # 1) Key-Check (DataParallel etc.)
                first_k = next(iter(state.keys()))
                print(f"[DBG] ep={ep} first_key={first_k}")

                # 2) non-finite Keys finden (nur Anzahl + erste 3 Keys)
                bad_keys = [k for k, v in state.items() if not torch.isfinite(v).all()]
                print(f"[DBG] ep={ep} nonfinite_keys={len(bad_keys)} sample={bad_keys[:3]}")

                # 3) robuste Signatur (inf/nan werden neutralisiert)
                sig_state = 0.0
                for v in state.values():
                    vv = torch.nan_to_num(v.float(), nan=0.0, posinf=0.0, neginf=0.0)
                    sig_state += float(vv.abs().sum())
                print(f"[DBG] ep={ep} sig_state_abs={sig_state:.6e}") #bis hier alles zum Debuggen


            net.load_state_dict(state)

            if DEBUG: #ab hier alles zum Debuggen
                sd = net.state_dict()
                sig_net = 0.0
                for v in sd.values():
                    vv = torch.nan_to_num(v.float(), nan=0.0, posinf=0.0, neginf=0.0)
                    sig_net += float(vv.abs().sum())
                print(f"[DBG] ep={ep} sig_net_abs={sig_net:.6e}") #bis hier alles zum Debuggen


                sd = net.state_dict() #nur zum Debuggen
                total2 = 0.0 #nur zum Debuggen
                for v in sd.values(): #nur zum Debuggen
                    total2 += float(v.float().sum()) #nur zum Debuggen
                print(ep, "sum(net.state_dict) =", total2) #nur zum Debuggen

            net.eval()

            if DEBUG:
                sd = net.state_dict() #nur zum Debuggen
                k = next(iter(sd)) #nur zum Debuggen
                print(ep, k, sd[k].view(-1)[0].item()) #nur zum Debuggen


            dice, haus, median = evaluate(net, valid_loader, vis, {"model": model_name, "task": task, "fold": fold, "epoch": ep, "saveExamples": saveExamples, "vis_path": vis_path})
            print(f"{model_name} | best_upto_{ep}: DICE={dice}  HAUS={haus} HAUS_MEDIAN={median}")

            rows.append({
                "task": args.task,
                "model": model_name,
                "fold": args.fold,
                "upto_epoch": ep,
                "dice": f"{dice:.3f}".replace(".", ","),
                "hausdorff_arithmetisch": f"{haus:.3f}".replace(".", ","),
                "hausdorff_median": f"{median:.3f}".replace(".",","),
                "ckpt_path": ckpt_path
            })
        
        if not rows:
            print("[INFO] Keine gültigen Ergebnisse - überspringe CSV")
            return

        out_csv = os.path.join(
            csv_path,
            f"{args.task}_{model_name}_fold{args.fold}.csv"
        )

        summary_csv = os.path.join(
            csv_path,
            f"{args.task}_{model_name}_all_folds.csv"
        )

        with open(summary_csv, "a+", newline="", encoding="utf-8") as f:
            #makes sure that only one thread is writing at the same time
            fcntl.flock(f, fcntl.LOCK_EX)

            f.seek(0)
            has_content = f.read(1) != ""
            f.seek(0, os.SEEK_END)

            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), delimiter=";")

            if not has_content:
                writer.writeheader()

            writer.writerows(rows)

            f.flush()
            os.fsync(f.fileno())
            fcntl.flock(f, fcntl.LOCK_UN)

        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys(),delimiter=";")
            w.writeheader()
            w.writerows(rows)

        print(f"CSV geschrieben: {out_csv}")
        print(f"Zur Gesamt-CSV hinzugefügt: {summary_csv}")
        return out_csv

    fold = int(args.fold)
    task = args.task
    saveExamples = args.saveExamples

    out1 = run_model(args.model,fold,task,saveExamples = saveExamples)
    print("\nFertig:", out1)


if __name__ == "__main__":
    main()
