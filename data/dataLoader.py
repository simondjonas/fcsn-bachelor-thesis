import os, sys, glob, random

import pandas as pd
import numpy as np
import torch

from PIL import Image
from skimage.exposure import rescale_intensity


from torchvision import transforms as T
from torch.utils.data import Dataset, DataLoader

from toolz import *
from toolz.curried import *
from toolz.curried.operator import *

try    : from .utils import *
except : from  utils import *

####################################################################
def MakeDataLoader(dataPath,                   
                   inputSize = [256, 312, 512][0],
                   task      = ["PET", "ISIC", "PROSTATE", "RIM_CUP", "RIM_DISC"][0],
                   mode      = ["train", "valid", "test"][0],
                   fold      = [0,1,2,3,4][0],
                   maskType  = ["original", ("fourier", 200)][0],
                   batchN    = 12, 
                   cpuN      = 12,
                   noiseType = (None, None),
                   augType   = ["aug0", "aug1"][0]):
    
    """
    dataPath : location of dataset
    """
    
    aug = {"aug0" : Aug0, "aug1" : Aug1}[augType](mode, task, inputSize, maskType, noiseType)
    
    return DataLoader(MyDataset(dataPath, task = task, mode = mode, fold = fold, augment = aug),
                      batch_size     = batchN,
                      num_workers    = cpuN,
                      shuffle        = True if mode == "train" else False,
                      pin_memory     = True if mode == "train" else False,
                      drop_last      = True,
                      worker_init_fn = lambda _ : np.random.seed(),
                      timeout=300)

####################################################################
class MyDataset(Dataset):
    def __init__(self, dataPath,
                 task      = ["PET", "ISIC", "PROSTATE", "RIM_CUP", "RIM_DISC"][0],
                 mode      = ["train", "valid"][0],
                 fold      = [0,1,2,3,4][0],
                 augment   = identity):
        
        self.mode    = mode
        self.task    = task
        self.augment = augment
        self.pts     = {"PET"      : parsePET,
                        "ISIC"     : parseISIC,
                        "PROSTATE" : parsePROSTATE,
                        "RIM_CUP"  : parseRIMCUP,
                        "RIM_DISC" : parseRIMDISC}[task](dataPath, mode, fold)
                
    def __len__(self):
        return len(self.pts)
    
    def __getitem__(self, i):
        
        if self.task in ["PET", "ISIC", "RIM_CUP", "RIM_DISC"]:
            
            imagePath, labelPath = self.pts[i]

            # Robust: falls die Image-Datei nicht unter dem ursprünglichen Pfad existiert,
            # probieren wir alternative Endungen (.png, .jpg, .jpeg).
            if not os.path.exists(imagePath):
                base, ext = os.path.splitext(imagePath)
                for alt_ext in [".png", ".jpg", ".jpeg"]:
                    candidate = base + alt_ext
                    if os.path.exists(candidate):
                        # Debug-Ausgabe (optional)
                        #print(f"[MyDataset] labelPath angepasst: {labelPath} -> {candidate}")
                        imagePath = candidate
                        break
                else:
                    # Wenn wir hier landen, gibt es wirklich keine passende Maske
                    raise FileNotFoundError(f"Imagedatei nicht gefunden: {imagePath}")
            
            image = Image.open(imagePath)

            # Robust: falls die Label-Datei nicht unter dem ursprünglichen Pfad existiert,
            # probieren wir alternative Endungen (.png, .jpg, .jpeg).
            if not os.path.exists(labelPath):
                base, ext = os.path.splitext(labelPath)
                for alt_ext in [".png", ".jpg", ".jpeg"]:
                    candidate = base + alt_ext
                    if os.path.exists(candidate):
                        # Debug-Ausgabe (optional)
                        #print(f"[MyDataset] labelPath angepasst: {labelPath} -> {candidate}")
                        labelPath = candidate
                        break
                else:
                    # Wenn wir hier landen, gibt es wirklich keine passende Maske
                    raise FileNotFoundError(f"Labeldatei nicht gefunden: {labelPath}")
                
            label = Image.open(labelPath)

            # 🔴 WICHTIG: Maske auf Graustufen reduzieren
            if label.mode != "L":
                label = label.convert("L")

            name  = imagePath.split("/")[-1].split(".")[0]
            
        if self.task in ["PROSTATE"]:
            
            dataPath = self.pts[i]
            
            data = np.load(dataPath)            
            
            image = data[:-1]
            label = data[-1]             
            name  = dataPath.split("/")[-1].split(".")[0]
                        
        image, label = self.augment( (image, label) )

        image = torch.tensor(image).type(torch.float32)
        label = torch.tensor(label)
        
        return image, label, name
    
@curry    
def parsePET(dataPath, mode, fold):
    
    """
    reads list of image and label paths [(imgPaths, labelPaths)]        
    """
    
    names = pd.read_csv(f"{dataPath}/trainval.txt", sep = " ", header = None).iloc[:, 0].to_list()

    paths = [(f"{dataPath}/images/{name}.jpg", f"{dataPath}/trimaps/{name}.png")
             for name
             in names]

    if mode == "train": 
        return paths[:int(len(paths) * 0.8)]
    if mode == "valid": 
        return paths[int(len(paths) * 0.8):]
    
@curry    
def parseISIC(dataPath, mode, fold):
    """
    reads list of image and label paths [(imgPaths, labelPaths)]        
    """    
    
    getMaskpath = lambda imagePath : imagePath.replace(".jpg","_segmentation.png").replace("images", "masks")
    
    if mode != "test":
        
        imagePaths = glob.glob(f"{dataPath}/train/images/*.jpg")
        maskPaths  = compose(list, map(getMaskpath))(imagePaths)

        datapoints = list(zip(imagePaths, maskPaths))

        #Beginn Simons Code
        partitions = list(partition_all(len(datapoints)//5, datapoints))

        n_parts = len(partitions)
        print(f"[parseISIC] len(datapoints)={len(datapoints)}, #partitions={n_parts}")

        if n_parts == 6:
            # ursprüngliches Verhalten beibehalten: 6 → 5 Folds machen
            partitions[4] = partitions[4] + partitions[5]
            del partitions[5]
        elif n_parts == 5:
            # schon 5 Folds, nichts zu tun
            pass
        else:
            # alles andere ist verdächtig → klarer Fehler statt IndexError
            raise ValueError(f"parseISIC: Erwartet 5 oder 6 Partitionen, aber {n_parts} bekommen.")
        #Ende Simons Code

        if mode == "train" :
            return reduce(add, partitions[:fold] + partitions[fold+1:])

        if mode == "valid":
            return partitions[fold]
    
    if mode == "test" :
        
        imagePaths = glob.glob(f"{dataPath}/valid/images/*.jpg")
        maskPaths  = compose(list, map(getMaskpath))(imagePaths)

        datapoints = list(zip(imagePaths, maskPaths))

        return datapoints
    
@curry
def parseRIMCUP(dataPath, mode, _):
    """
    reads list of image and label paths [(imgPaths, labelPaths)]        
    """

    getMaskpath = lambda imagePath : f"{dataPath}/RIM-ONE_DL_256_reference_segmentations/{type}/"+\
                                     imagePath.split('/')[-1][:-4]+'-1-Cup-T.png'
    imagePaths = []
    maskPaths = []
    RIM_mode = 'training_set' if mode == 'train' else 'test_set'
    for type in ['normal', 'glaucoma']:
        imagePaths_tmp = glob.glob(f"{dataPath}/RIM-ONE_DL_256_images/partitioned_randomly/{RIM_mode}/{type}/*.jpg")
        imagePaths_tmp += glob.glob(f"{dataPath}/RIM-ONE_DL_256_images/partitioned_randomly/{RIM_mode}/{type}/*.png")
        imagePaths_tmp += glob.glob(f"{dataPath}/RIM-ONE_DL_256_images/partitioned_randomly/{RIM_mode}/{type}/*.jpeg")

        imagePaths_tmp = sorted(set(imagePaths_tmp))

        maskPaths_tmp = compose(list, map(getMaskpath))(imagePaths_tmp)
        imagePaths.extend(imagePaths_tmp)
        maskPaths.extend(maskPaths_tmp)
        
    return list(zip(imagePaths, maskPaths))

@curry
def parseRIMDISC(dataPath, mode, _):
    """
    reads list of image and label paths [(imgPaths, labelPaths)]        
    """

    getMaskpath = lambda imagePath : f"{dataPath}/RIM-ONE_DL_256_reference_segmentations/{type}/"+\
                                     imagePath.split('/')[-1][:-4]+'-1-Disc-T.png'
    imagePaths = []
    maskPaths = []
    RIM_mode = 'training_set' if mode == 'train' else 'test_set'
    for type in ['normal', 'glaucoma']:
        imagePaths_tmp = glob.glob(f"{dataPath}/RIM-ONE_DL_256_images/partitioned_randomly/{RIM_mode}/{type}/*.png")
        imagePaths_tmp += glob.glob(f"{dataPath}/RIM-ONE_DL_256_images/partitioned_randomly/{RIM_mode}/{type}/*.jpg")
        imagePaths_tmp += glob.glob(f"{dataPath}/RIM-ONE_DL_256_images/partitioned_randomly/{RIM_mode}/{type}/*.jpeg")

        imagePaths_tmp = sorted(set(imagePaths_tmp))

        maskPaths_tmp = compose(list, map(getMaskpath))(imagePaths_tmp)
        imagePaths.extend(imagePaths_tmp)
        maskPaths.extend(maskPaths_tmp)
        
    return list(zip(imagePaths, maskPaths))

def parsePROSTATE(dataPath, mode, fold):
    
    folders = glob.glob(f"{dataPath}/*")
    
    random.seed(0) ; random.shuffle(folders)
    
    # unpack all
    if mode == "train":        
        folders = folders[:int(len(folders) * 0.8)]
    else:
        folders = folders[int(len(folders) * 0.8):]
        
    filess = map(lambda folder : glob.glob(f"{folder}/*"))(folders)
    files = reduce(add)(filess)
        
    return files
####################################################################    


@curry
def Aug0(mode, task, inputSize, maskType, noiseType, data) :
    
    if mode == "train" :
        augPixel = compose(np.array, lambda x : x.permute(1,2,0), Normalize(task), ColorJitter() if task != "PROSTATE" else identity)
        augSpace = compose(Padding(pad_size = 5), RandomFlip(), RandomCrop(inputSize - 10), Resize(inputSize + 50) if 'RIM' not in task else identity)       
        augFft   = compose(GetFourierCoef(vec_len=maskType[1]) if maskType != "original" else identity)
        
    if mode != "train" :
        augPixel = compose(np.array, lambda x : x.permute(1,2,0), Normalize(task), AddNoise(noiseType))
        augSpace = compose(Padding(pad_size = 5), CenterCrop(inputSize - 10), Resize(inputSize + 50) if 'RIM' not in task else identity)            
        augFft   = compose(GetFourierCoef(vec_len=maskType[1]) if maskType != "original" else identity)

    image, label = data
    
    image = np.array(augPixel(image))
    label = (np.array(label) != 2).astype(int) if task == "PET" else (np.array(label)>0).astype(int)
        
    image, label = augSpace((image, label))
    
    label = augFft(label)
    
    return image.transpose(-1,0,1), label

@curry
def Aug1(mode, task, inputSize, maskType, noiseType, data):
    
    if mode == "train" :
        augPixel = compose(np.array, lambda x : x.permute(1,2,0), Normalize(task))
        augSpace = compose(Padding(pad_size = 5), Resize(inputSize-10))
        augFft = (GetFourierCoef(vec_len=maskType[1]) if (maskType != "original") else identity)
        
    if mode != "train" : 
        augPixel = compose(np.array, lambda x : x.permute(1,2,0), Normalize(task), AddNoise(noiseType))
        augSpace = compose(Padding(pad_size = 5), Resize(inputSize-10))
        augFft = (GetFourierCoef(vec_len=maskType[1]) if (maskType != "original") else identity)

    image, label = data
    
    image = np.array(augPixel(image))
    label = (np.array(label) != 2).astype(int) if task == "PET" else (np.array(label)>0).astype(int)
    
    image, label = augSpace((image, label))
    
    label = augFft(label)
    
    return image.transpose(-1,0,1), label

if __name__ == "__main__" :
    
    import time
    from matplotlib import pyplot as plt
    
    def normalise(x):
        val_max = 1
        val_min = 0
        y = ( x - torch.min(x) ) * (val_max - val_min) / ( torch.max(x) - torch.min(x) ) + val_min
        return y
                 
    task      = "ISIC"   
    dataPath  = f"../data/datasets/ISIC/processed"
    fold      = 4
    maskType  = "original"
    inputSize = 256

    validLoader = MakeDataLoader(dataPath,
                                 inputSize = inputSize,
                                 task      = task,
                                 mode      = "valid",
                                 fold      = fold,
                                 maskType  = maskType,
                                 batchN    = 1,
                                 cpuN      = 1)
    
    trainLoader = MakeDataLoader(dataPath,
                                 inputSize = inputSize,
                                 task      = task,
                                 mode      = "train",
                                 fold      = fold,
                                 maskType  = maskType,
                                 batchN    = 1,
                                 cpuN      = 1)
    
    print("trainLoader: ", len(trainLoader))
    print("validLoader: ", len(validLoader))
    
    for batch in trainLoader:
        
        image, label, name = map(first)(batch)
        
        print(image.mean())
        print(torch.unique(label))
        
        plt.imshow(normalise(image).permute(1,2,0))
        plt.imshow(label, alpha = 0.5)
        plt.title(name)
        plt.show()