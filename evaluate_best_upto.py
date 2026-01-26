import os
import csv
import torch
from tqdm import tqdm
from argparse import ArgumentParser

from data.dataLoader import MakeDataLoader
from visualisation.Visualization2 import visualisation

from model.FFTNet import FFTNet
from model.FFTNet import FFTNet_DSNT

from scipy.spatial.distance import directed_hausdorff
import numpy as np
from visualisation.vis_hausdorff import export_hausdorff_examples


@torch.no_grad()
def validStep(x, y, net):
    outputs = net(x)
    loss = net.getLoss(outputs, y)
    return loss, outputs["logit"]


def getMetric(pred, mask):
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

    DEBUG_EVAL = True #nur zum Debuggen
    print("len(dataloader.dataset):") #nur zum Debuggen
    print(len(dataloader.dataset)) #nur zum Debuggen
    flag = False #nur zum Debuggen
    device = next(net.parameters()).device

    for batch_idx, (x, y, _) in enumerate(tqdm(dataloader)): #for (x, y, _) in tqdm(dataloader):, Rest nur zum Debuggen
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
            x, y, name = next(iter(dataloader))
            print("image shape:", getattr(x, "shape", None), "dtype:", getattr(x, "dtype", None))
            print("label shape:", getattr(y, "shape", None), "dtype:", getattr(y, "dtype", None))
            print("label min/max:", float(y.min()), float(y.max())) #bis hier nur zum Debuggen
        
        metrics = getMetric(pred, mask)
        dice_sum += metrics["dice"]
        haus_sum += metrics["haus"]
        haus_list.append(metrics["haus"])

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


def main():
    ap = ArgumentParser()
    ap.add_argument("--task", default="ISIC")
    ap.add_argument("--dataPath", default="/scratch/tmp/s_jona03")
    ap.add_argument("--ckptRoot", default="/scratch/tmp/s_jona03/ckpt")
    ap.add_argument("--encoderName", default="ResNet")
    ap.add_argument("--learnSize", type=int, default=21)
    ap.add_argument("--codeSize", type=int, default=71)
    ap.add_argument("--inputSize", type=int, default=256)
    ap.add_argument("--fold", default="0")
    ap.add_argument("--cpuN", type=int, default=4)
    ap.add_argument("--gpu", action="store_true", help="GPU benutzen, wenn verfügbar")
    args = ap.parse_args()

    device = "cuda" if (args.gpu and torch.cuda.is_available()) else "cpu"
    print(f"Device: {device}")

    # Gemeinsame Objekte
    vis = visualisation(args.learnSize, args.codeSize, args.inputSize)
    valid_loader = build_valid_loader(args.dataPath, args.task, args.inputSize, args.fold, args.codeSize, args.cpuN)

    # Checkpoints die ausgewertet werden sollen
    epochs = [100, 200, 300, 400]

    def run_model(model_name, fold, task):
        # Modell bauen
        if model_name == "FFTNet":
            net = FFTNet.NETS(args.encoderName, args.inputSize, args.learnSize)
        elif model_name == "FFTDSNTNet":
            cov = 0.1
            net = FFTNet_DSNT.NETS(args.encoderName, args.inputSize, args.learnSize, cov=cov)
        else:
            raise ValueError(model_name)

        net = net.to(device)

        out_dir = os.path.join("vis", task, model_name, f"fold{fold}")
        export_hausdorff_examples(
            model=net,
            dataloader=valid_loader,
            device=device,
            out_dir=out_dir,
            k=5,
            thr=0.5
        )

        # DSNT: initialize_Scale braucht einen valid-loader (wie in deinem Notebook)
        if model_name == "FFTDSNTNet":
            temp_loader = build_valid_loader(args.dataPath, args.task, args.inputSize, args.fold, args.codeSize, args.cpuN)
            net.initialize_Scale(temp_loader)

        ckpt_dir = f"{args.ckptRoot}/{args.task}/{model_name}/{args.encoderName}_{args.learnSize}/{args.fold}"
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

            sd = net.state_dict() #nur zum Debuggen
            k = next(iter(sd)) #nur zum Debuggen
            print(ep, k, sd[k].view(-1)[0].item()) #nur zum Debuggen


            dice, haus, median = evaluate(net, valid_loader, vis, {"model": model_name})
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

        out_csv = f"{args.task}_{model_name}_fold{args.fold}.csv"
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys(),delimiter=";")
            w.writeheader()
            w.writerows(rows)

        print(f"CSV geschrieben: {out_csv}")
        return out_csv

    fold = int(args.fold)
    task = args.task 
    out1 = run_model("FFTNet",fold,task)
    out2 = run_model("FFTDSNTNet",fold,task)
    print("\nFertig:", out1, out2)


if __name__ == "__main__":
    main()
