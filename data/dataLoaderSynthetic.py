import random

from toolz import *
from toolz.curried import *
from toolz.curried.operator import *
from itertools import islice

import pandas as pd
import numpy as np
import torch

import PIL
from PIL import Image

from torchvision import transforms as T
from torch.utils.data import Dataset, DataLoader
from .utils import *

from scipy.special import binom
import cv2

####################################################################
def MakeFakeDataLoader(imSize    = [256, 312, 512][0],
                       mode      = ["train", "valid"][0],
                       maskType  = ["original", ("fourier", 200)][0],
                       augment   = identity,
                       nSample   = 200,
                       rad       = [.2, .5],
                       edgy      = [.05, .1],
                       n         = [3, 5],
                       batchN    = 1, 
                       cpuN      = 8,
                       augType   = ["aug0", "aug1"][1]):
    
    aug = {"aug0" : Aug0, "aug1" : Aug1}[augType](mode, "ISIC", imSize, maskType)
    
    return DataLoader(FakeDataset(mode = mode,
                                  augment = aug,
                                  nSample = nSample,
                                  imSize = imSize,
                                  rad = rad,
                                  edgy = edgy,
                                  n = n),
                      batch_size     = batchN,
                      num_workers    = cpuN,
                      shuffle        = True if mode == "train" else False,
                      pin_memory     = False if mode == "train" else False,
                      drop_last      = True,
                      worker_init_fn = lambda _ : np.random.seed())
####################################################################
class FakeDataset(Dataset):
    
    def __init__(self,
                 mode    = ["train", "valid"][0],
                 augment = identity,
                 nSample = 1000,
                 imSize  = 256, 
                 rad     = [.5, .5],
                 edgy    = [.05, .05],
                 n       = [5, 10]) :
        
        self.mode = mode
        self.augment = augment 
        self.nSample = nSample
        
        self.gen = Synthetic(imSize=imSize, rad=rad, edgy=edgy, n=n)
                
    def __len__(self):
        return self.nSample
    
    def __getitem__(self, i):
        
        image, label = next(self.gen)
        
        image = PIL.Image.fromarray(image)
        
        image, label = self.augment( (image, label) )

        image = torch.tensor(image).type(torch.float32)
        
        label = torch.tensor(label)

        return image, label, str(i) + ".jpg"
####################################################################    
class Synthetic :
    
    def __init__(self, imSize = 256, rad = [.2, .5], edgy = [.05, .1], n = [3, 10]):
    
        self.imSize = imSize
        self.rad    = rad
        self.edgy   = edgy
        self.n      = n
        
    def __next__(self):
        
        x,y, _ = get_bezier_curve(get_random_points(n=random.randint(*self.n), scale = self.imSize * 0.7),
                                  rad  = random.uniform(*self.rad),
                                  edgy = random.uniform(*self.edgy))
        
        points = np.int32(np.array(list(zip(x,y))) + (self.imSize * 0.2))
        
        img = np.zeros((self.imSize, self.imSize))
                 
        _ = cv2.fillPoly(img, pts = [points], color = (255, 255, 255))
        
        mask = np.copy(img == 255).astype(np.uint8)
        img  = np.stack([img] * 3, axis = -1).astype(np.uint8)
        
        return img, mask
    
    def __iter__(self):
        return self    
####################################################################    
@curry
def Aug0(mode, task, inputSize, maskType, data) :
    
    if mode == "train" :
        augPixel = compose(np.array, lambda x : x.permute(1,2,0), Normalize(task), ColorJitter())
        augSpace = compose(Padding(pad_size = 5), RandomFlip(), RandomCrop(inputSize - 10), Resize(inputSize + 50))        
        augFft   = compose(GetFourierCoef(vec_len=maskType[1]) if maskType != "original" else identity)
        
    if mode == "valid" :
        augPixel = compose(np.array, lambda x : x.permute(1,2,0), Normalize(task))
        augSpace = compose(Padding(pad_size = 5), RandomCrop(inputSize - 10), Resize(inputSize + 50))            
        augFft   = compose(GetFourierCoef(vec_len=maskType[1]) if maskType != "original" else identity)

    image, label = data
    
    image = np.array(augPixel(image))
    label = (np.array(label) != 2).astype(int) if task == "PET" else (np.array(label)>0).astype(int)
        
    image, label = augSpace((image, label))
    
    label = augFft(label)
    
    return image.transpose(-1,0,1), label
####################################################################
@curry
def Aug1(mode, task, inputSize, maskType, data):
    
    """
    to HongFei: the sturcture is modified to match with Aug0, but the effect shoud be identical to the previous.
    """

    if mode == "train" :
        augPixel = compose(np.array, lambda x : x.permute(1,2,0), Normalize(task))
        augSpace = compose(Padding(pad_size = 5), Resize(inputSize-10))
        augFft = (GetFourierCoef(vec_len=maskType[1]) if (maskType != "original") else identity)
        
    if mode == "valid" : # same as train
        augPixel = compose(np.array, lambda x : x.permute(1,2,0), Normalize(task))
        augSpace = compose(Padding(pad_size = 5), Resize(inputSize-10))
        augFft = (GetFourierCoef(vec_len=maskType[1]) if (maskType != "original") else identity)

    image, label = data
    
    image = np.array(augPixel(image))
    label = (np.array(label) != 2).astype(int) if task == "PET" else (np.array(label)>0).astype(int)
    
    image, label = augSpace((image, label))
    
    label = augFft(label)
    
    return image.transpose(-1,0,1), label    
        

bernstein = lambda n, k, t: binom(n,k)* t**k * (1.-t)**(n-k)

def bezier(points, num=200):
    N = len(points)
    t = np.linspace(0, 1, num=num)
    curve = np.zeros((num, 2))
    for i in range(N):
        curve += np.outer(bernstein(N - 1, i, t), points[i])
    return curve

class Segment():
    def __init__(self, p1, p2, angle1, angle2, **kw):
        self.p1 = p1; self.p2 = p2
        self.angle1 = angle1; self.angle2 = angle2
        self.numpoints = kw.get("numpoints", 100)
        r = kw.get("r", 0.3)
        d = np.sqrt(np.sum((self.p2-self.p1)**2))
        self.r = r*d
        self.p = np.zeros((4,2))
        self.p[0,:] = self.p1[:]
        self.p[3,:] = self.p2[:]
        self.calc_intermediate_points(self.r)

    def calc_intermediate_points(self,r):
        self.p[1,:] = self.p1 + np.array([self.r*np.cos(self.angle1),
                                    self.r*np.sin(self.angle1)])
        self.p[2,:] = self.p2 + np.array([self.r*np.cos(self.angle2+np.pi),
                                    self.r*np.sin(self.angle2+np.pi)])
        self.curve = bezier(self.p,self.numpoints)


def get_curve(points, **kw):
    segments = []
    for i in range(len(points)-1):
        seg = Segment(points[i,:2], points[i+1,:2], points[i,2],points[i+1,2],**kw)
        segments.append(seg)
    curve = np.concatenate([s.curve for s in segments])
    return segments, curve

def ccw_sort(p):
    d = p-np.mean(p,axis=0)
    s = np.arctan2(d[:,0], d[:,1])
    return p[np.argsort(s),:]

def get_bezier_curve(a, rad=0.2, edgy=0):
    """ given an array of points *a*, create a curve through
    those points. 
    *rad* is a number between 0 and 1 to steer the distance of
          control points.
    *edgy* is a parameter which controls how "edgy" the curve is,
           edgy=0 is smoothest."""
    p = np.arctan(edgy)/np.pi+.5
    a = ccw_sort(a)
    a = np.append(a, np.atleast_2d(a[0,:]), axis=0)
    d = np.diff(a, axis=0)
    ang = np.arctan2(d[:,1],d[:,0])
    f = lambda ang : (ang>=0)*ang + (ang<0)*(ang+2*np.pi)
    ang = f(ang)
    ang1 = ang
    ang2 = np.roll(ang,1)
    ang = p*ang1 + (1-p)*ang2 + (np.abs(ang2-ang1) > np.pi )*np.pi
    ang = np.append(ang, [ang[0]])
    a = np.append(a, np.atleast_2d(ang).T, axis=1)
    s, c = get_curve(a, r=rad, method="var")
    x,y = c.T
    return x,y, a


def get_random_points(n=5, scale=0.8, mindst=None, rec=0):
    """ create n random points in the unit square, which are *mindst*
    apart, then scale them."""
    mindst = mindst or .7/n
    a = np.random.rand(n,2)
    d = np.sqrt(np.sum(np.diff(ccw_sort(a), axis=0), axis=1)**2)
    if np.all(d >= mindst) or rec>=200:
        return a*scale
    else:
        return get_random_points(n=n, scale=scale, mindst=mindst, rec=rec+1)

if __name__ == "__main__" :
    
    from matplotlib import pyplot as plt
    
    dataloader = MakeFakeDataLoader(mode = "train", augment = Aug0)
    
    for images, labels, _ in dataloader:

        image = images[0]
        label = labels[0]
        
        plt.imshow(image.permute(1,2,0))
        plt.show()
        plt.imshow(label)
        plt.show()    
    
 