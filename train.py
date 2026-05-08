import os
from tqdm import tqdm
#import warnings

from argparse import ArgumentParser

from toolz import *
from toolz.curried import *

import numpy as np
import torch

from data.dataLoader import MakeDataLoader

from model.FFTNet import FFTNet
from model.FFTNet import FFTNet_DSNT
from model.FFTNet import FFTNet_JSD
from model.UNet import UNet
from model.DeepLab import DeepLab 
from model.NonLocal import NonLocal
from model.TRANS import TRANS 

from utils import GET_OPTIMIZER

from visualisation.Visualization import visualisation
from datetime import datetime
#warnings.filterwarnings('ignore')
#device decides wether the computation is run on gpu or cpu. Computation is run on gpu if available.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def parse():

    parser = ArgumentParser()

    parser.add_argument("--dataPath", type=str, default="./data/datasets")
    parser.add_argument("--logPath", type=str, default="./log")
    parser.add_argument("--ckptPath", type=str, default="./ckpt")
    parser.add_argument("--visPath", type=str, default="./vis")
    
    # training related
    parser.add_argument("--task", type=str, default="ISIC", help = "PET | ISIC | PROSTATE | FETAL | RIM_CUP | RIM_DISC")
    parser.add_argument("--augType", type=str, default="aug0", help = "aug0 | aug1")
    parser.add_argument("--model", type=str, default="TRANS", help = "FFTNet | FFTDSNTNet | UNet | DeepLab | NonLocal | TRANS | FFTJSDNet" )
    parser.add_argument("--lossType", type=str, default="dice", help = "dice | shift_invariant | lovasz")
    parser.add_argument("--fold", type=str, default = "0", help = " 0 | 1 | 2 | 3 | 4")
        
    # hyper parameter
    parser.add_argument("--inputSize", type=int, default=256)    
    parser.add_argument("--batchN", type=int, default=8)
    parser.add_argument("--epochN", type=int, default=2) #default von 350 auf 2 geaendert
    parser.add_argument("--optimizer", type=str, default="Adam")
    parser.add_argument("--lr", type=float, default= 3e-4)
    parser.add_argument("--weight_decay", type=float, default= 0)
    
    #hardware
    parser.add_argument("--cpuN", type=int, default=4)
    parser.add_argument("--gpuN", type=str, default="1", help = "0|1|2|3")
    
    #model specific args
    parser.add_argument("--learnSize", type=int, default=21)
    parser.add_argument("--encoderName", type=str, default="ResNet50")
    parser.add_argument("--modelName", type=str, default="standard")

    parser.add_argument(
    "--no-coord",
    action="store_false",
    dest="coord",
    help="Disable coordinate channels. By default, the network uses CoordConv-style inputs "
         "by augmenting the image with normalized x and y coordinate channels (resulting in 5 input channels). "
         "Using this flag switches to standard 3-channel input without explicit spatial information. "
         "This option is only applicable to FFTNet, FFTDSNTNet, and FFTJSDNet. "
         "All other networks do not use coordinate channels by default."
    )
    parser.set_defaults(coord=True)
    
    config = first(parser.parse_known_args())
    
    # pick a gpu that has the largest space
    #os.environ["CUDA_DEVICE_ORDER"]    = "PCI_BUS_ID"
    #os.environ['CUDA_LAUNCH_BLOCKING'] = "3"
    #os.environ["CUDA_VISIBLE_DEVICES"] = str(config.gpuN)
    
    #if "FFT" not in config.model:
    #    config.epochN = 200
    
    if config.model == "FFTNet":
        
        config.learnSize   = config.learnSize 
        config.codeSize    = 71
        net = FFTNet.NETS(config.encoderName, config.inputSize, config.learnSize, coord=config.coord, lossType = config.lossType)

    if config.model == "FFTDSNTNet":
        
        config.learnSize   = config.learnSize 
        config.codeSize    = 71
        config.cov         = 0.005
        net = FFTNet_DSNT.NETS(config.encoderName, config.inputSize, config.learnSize, cov = config.cov, coord=config.coord, lossType = config.lossType)

    if config.model == "FFTJSDNet":
        
        config.learnSize   = config.learnSize 
        config.codeSize    = 71
        config.cov         = 0.005
        net = FFTNet_JSD.NETS(config.encoderName, config.inputSize, config.learnSize, cov = config.cov, coord=config.coord, lossType = config.lossType)     
        
    if config.model == "UNet":
        net = UNet.NETS(modelName = config.modelName, lossType = config.lossType)
        
    if config.model == "DeepLab":
        net = DeepLab.NETS(modelName = config.modelName, encoderName = "resnet50", lossType = config.lossType, outputStride = 8)
        
    if config.model == "NonLocal":
        net = NonLocal.NETS()
        
    if config.model == "TRANS":
        net = TRANS.NETS()                
                
    return config, net

def trainStep(x, y, net, optimizer, clip_norm=1.0):

    optimizer.zero_grad()
    
    outputs = net(x)
    
    loss = net.getLoss(outputs, y)
    
    loss.backward()

        # --- gradient clipping ---
    torch.nn.utils.clip_grad_norm_(net.parameters(), clip_norm)

    optimizer.step()
    
    return loss, outputs['logit']

@torch.no_grad()
def validStep(x, y, net):
    
    outputs = net(x)
    
    loss = net.getLoss(outputs, y)
    
    return loss, outputs['logit']

def getMetric(pred, mask):
    
    dice_score = lambda pred, mask : torch.sum(pred[mask==1])*2.0 / (torch.sum(pred) + torch.sum(mask))     
    
    dice = np.array(dice_score(pred.view(-1), mask.view(-1)))

    return {'dice' : dice}
    
def saveResults(cases, net, savePath, vis):
    """
    cases: a dictionary with key (name of the dataloader) and value (dataloader), e.g. {'train':trainDataloader,'valid':validDataloader}
    """
    
    for case in cases:
        savePathCase = os.path.join(savePath, case)
        os.makedirs(savePathCase, exist_ok=True)
        for i, (x, y, fNames) in enumerate(cases[case]):
            x = x.to(device, dtype=torch.float32)
            y = y.to(device, dtype=torch.float32)
            _, logit = validStep(x, y, net)
            for img, conFFT, predFFT, fName in zip(x, y, logit, fNames):
                # inside vis we used torch.tensor -> numpy.arry, so make sure tensors are NOT on GPU
                img, conFFT, predFFT = img.detach().cpu(), conFFT.detach().cpu(), predFFT.detach().cpu()
                vis.save_results(os.path.join(savePathCase, fName), \
                                 img, [conFFT, predFFT])

def train(trainDataLoader, validDataLoader, net, optimizer, config) :
    
    if config.model == "FFTDSNTNet" :
        net.initialize_Scale(validDataLoader)        
        print(net.DSNT_Scale)
    
    if "FFT" in config.model :
        vis = visualisation(config.learnSize, config.codeSize, config.inputSize)
    
    bestValidDice, bestValidHaus = 0, np.inf
    bestDiceEpoch, bestHausEpoch = 0, 0
    net.train()

    # IMPORTANT:
    # Freezing encoder BatchNorm improves stability for FFTNet (prevents running_var issues),
    # but causes severe performance degradation for FFTDSNTNet.
    # Therefore, BatchNorm freezing must NOT be applied to FFTDSNTNet.
    if(config.model == "FFNet"):
        freeze_encoder_batchnorm(net)  #to prevent blocks.1.running_var to become infinity

    save_config=True
    if save_config:
        job_id = os.environ.get("SLURM_JOB_ID")
        array_job_id = os.environ.get("SLURM_ARRAY_JOB_ID")
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        config_path = os.path.join(config.ckptPath, "config.txt")
        with open(config_path, "a", encoding="utf-8") as f:
            f.write(f"timestamp: {timestamp}\n")
            f.write(f"slurm_job_id: {job_id}\n")
            if(array_job_id is not None):
                f.write(f"slurm_array_job_id: {array_job_id}\n")
            for k, v in vars(config).items():
                f.write(f"{k}: {v}\n")
            f.write("===================\n")

    for i,e in enumerate(range(config.epochN)):
        
        # train 
        ######################################################
        lossTrain = 0
        net.train()

        # IMPORTANT:
        # Freezing encoder BatchNorm improves stability for FFTNet (prevents running_var issues),
        # but causes severe performance degradation for FFTDSNTNet.
        # Therefore, BatchNorm freezing must NOT be applied to FFTDSNTNet.
        if(config.model == "FFNet"):
            freeze_encoder_batchnorm(net)  #to prevent blocks.1.running_var to become infinity
        step = 0 #only for debugging
        for (x, y, _) in tqdm(trainDataLoader):
            x = x.to(device, dtype=torch.float32)
            y = y.to(device, dtype=torch.float32)

            loss, logit = trainStep(x,
                                    y,
                                    net,
                                    optimizer)
            
            lossTrain += loss.item()
            if step % 200 == 0: #only for debugging
                bad_buf = count_nonfinite_buffers(net)
                bad_par = count_nonfinite_params(net)
                if bad_buf or bad_par:
                    print("[NONFINITE] step", step,
                          "buffers:", bad_buf[:10],
                          "params:", bad_par[:10])
                    break
            step = step + 1 #only for debugging

            
        
        ######################################################

        #savePath = os.path.join(f"{config.visPath}/{config.task}/{config.model}", 'epoch_' + str(e))
        #os.makedirs(os.path.join(savePath,'valid'), exist_ok=True)

        # valid
        ######################################################
        lossValid = 0
        diceValid = 0
        #HausdorffValid = 0
        net.eval()        
        for (x, y, fName) in validDataLoader:
            x = x.to(device, dtype=torch.float32)
            y = y.to(device, dtype=torch.float32)

            loss, logit = validStep(x,
                                    y,
                                    net)
            
            logit  = logit.detach().cpu().squeeze()
            target = y.detach().cpu().squeeze()
            
            if "FFT" in config.model :
                
                pred = vis.draw_polygon(vis.get_contour(vis.pad_FFTs(logit))).type(torch.long)
                mask = vis.draw_polygon(vis.get_contour(target)).type(torch.long)
                
            else :
                
                pred = logit.argmax(0).type(torch.long)
                mask = target.type(torch.long)
                                        
            metrics = getMetric(pred, mask)
            
            lossValid += loss.item()
            diceValid += metrics['dice']
            
        lossTrain     = round(lossTrain / len(trainDataLoader), 3)
        currValidLoss = round(lossValid / len(validDataLoader), 3)
        currValidDice = round(diceValid / len(validDataLoader), 3)
        
        print(f"######## EPOCH : ({e}/{config.epochN}) / TRAIN LOSS : {lossTrain} ########\n")
        
        if currValidDice < bestValidDice:            
            print(f"(aborting) {currValidDice} : lower than the previous best DICE score {bestValidDice} ({bestDiceEpoch})")
            
        else:            
            print(f"(saving) {currValidDice} : higher than the previous best DICE score {bestValidDice} ({bestDiceEpoch})")            
            
            bestValidDice = currValidDice
            bestDiceEpoch = e
            
            if "FFT" in config.model : path = f"{config.ckptPath}/{config.task}/{config.model}/{config.encoderName}_{config.learnSize}/{config.fold}"
            else                     : path = f"{config.ckptPath}/{config.task}/{config.model}/{config.modelName}/{config.fold}"
                
            os.makedirs(f"{path}", exist_ok=True)
            torch.save(net.state_dict(), f"{path}/ckpt.pt")
        if (e + 1) in [100, 200, 300, 400]:
            if "FFT" in config.model : path = f"{config.ckptPath}/{config.task}/{config.model}/{config.encoderName}_{config.learnSize}/{config.fold}"
            else                     : path = f"{config.ckptPath}/{config.task}/{config.model}/{config.modelName}/{config.fold}"
                
            os.makedirs(f"{path}", exist_ok=True)

            # Ort des besten bisherigen Modells
            best_ckpt = os.path.join(path, "ckpt.pt")

            # Ziel: bestes Modell BIS Epoche N speichern
            target_ckpt = os.path.join(path, f"best_upto_{e+1}.pth")

            if os.path.exists(best_ckpt):
                # state_dict laden und unter neuem Namen speichern
                state = torch.load(best_ckpt, map_location="cpu")
                torch.save(state, target_ckpt)
                print(f"Saved best model up to epoch {e+1} → {target_ckpt}")
            else:
                print(f"WARNING: {best_ckpt} does not exist yet, cannot save best_upto_{e+1}")
            #ckpt_name = f"epoch_{e+1}.pth"
            #torch.save(net.state_dict(), os.path.join(path, ckpt_name))
#only for debugging (@author Simon Jonas)
def count_nonfinite_params(net):
    bad = []
    with torch.no_grad():
        for n, p in net.named_parameters():
            if not torch.isfinite(p).all():
                bad.append(n)
    return bad
#only for debugging (@author Simon Jonas)
def count_nonfinite_buffers(net):
    bad = []
    with torch.no_grad():
        for n, b in net.named_buffers():
            if not torch.isfinite(b).all():
                bad.append(n)
    return bad

def reset_encoder_batchnorm(net):
    """
    This function resets the batchnorm of a given net to prevent blocks.1.running_var 
    from becoming infinity. This problem occured many times during training before 
    this function was written.
    Args:
        net: The net which contains the batchnorm that needs to be reset.
    """
    for m in net.blocks.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.reset_running_stats()

def freeze_encoder_batchnorm(net):
    """
    This function freezes the batchnorm of a given net to prevent blocks.1.running_var 
    from becoming infinity. This problem occured many times during training before 
    this function was written.
    Args:
        net: The net which contains the batchnorm that needs to be freezed.
    """
    for m in net.blocks.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()
            
if __name__ == "__main__" :
    
    config, net = parse()
    print(config)
    
    print("Using device:", device)

    net = net.to(device)
    # IMPORTANT:
    # Resetting encoder BatchNorm improves stability for FFTNet (prevents running_var issues),
    # but can cause severe performance degradation for FFTDSNTNet.
    # Therefore, BatchNorm resetting must NOT be applied to FFTDSNTNet.
    if(config.model == "FFTNet"):
        reset_encoder_batchnorm(net) #to prevent blocks.1.running_var to become infinity

    # optmizer
    ###################################################    
    optimizer = GET_OPTIMIZER(net.parameters(), config.optimizer, config.lr, config.weight_decay)
    
    # dataloaders
    ###################################################
    trainDataLoader = MakeDataLoader(f"{config.dataPath}/{config.task}/processed",
                                      inputSize = config.inputSize,
                                      task      = config.task,
                                      mode      = "train",
                                      fold      = int(config.fold),
                                      maskType  = ("fourier", config.codeSize) if "FFT" in config.model else "original",
                                      batchN    = config.batchN, 
                                      cpuN      = config.cpuN,
                                      augType   = config.augType)
    
    validDataLoader = MakeDataLoader(f"{config.dataPath}/{config.task}/processed",
                                      inputSize = config.inputSize,
                                      task      = config.task,
                                      mode      = "valid",
                                      fold      = int(config.fold), 
                                      maskType  = ("fourier", config.codeSize) if "FFT" in config.model else "original",
                                      batchN    = 1, 
                                      cpuN      = config.cpuN,
                                      augType   = config.augType)
    
    print("len(trainDataLoader) =", len(trainDataLoader))  # Anzahl Batches pro Epoche debug info
    print("len(trainDataLoader.dataset) =", len(trainDataLoader.dataset))  # Anzahl Samples debug info

    # train & valid
    ###################################################
    train(trainDataLoader, validDataLoader,
          net,
          optimizer, 
          config)
