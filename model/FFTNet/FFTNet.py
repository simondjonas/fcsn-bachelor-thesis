import torch
import numpy as np

from toolz         import *
from toolz.curried import *

import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import alexnet, vgg16, resnet34, resnet50

try:
    from .ViT import VisionTransformer, CONFIGS as vitConfigs
    from .backbone.drn import drn_c_26 as DResNet
    from .coordConv import AddCoords
except:
    from ViT import VisionTransformer, CONFIGS as vitConfigs
    from backbone.drn import drn_c_26 as DResNet
    from coordConv import AddCoords
    
class NETS(nn.Module):
   
    def __init__(self, encoder_name, input_size, learnSize, coord = True, pretrained = False):
       
        super(NETS, self).__init__()
       
        blocks = {
            ""
            "AlexNet"    : lambda : nn.Sequential(*alexnet(pretrained=pretrained).features),
            "AlexNet_S"  : lambda : nn.Sequential(*get_children(alexnet(pretrained=pretrained).features)[:-1]),
            "VGGNet"     : lambda : nn.Sequential(vgg16(pretrained=pretrained).features),
            "VGGNet_S"   : lambda : nn.Sequential(*get_children(vgg16(pretrained=pretrained).features)[:-10]),
            "VGGNet_VS"  : lambda : nn.Sequential(*get_children(vgg16(pretrained=pretrained).features)[:-15]),
            "DResNet"    : lambda : nn.Sequential(*list(DResNet(pretrained=False).children())[:-2]),
            "ResNet"     : lambda : nn.Sequential(*list(resnet34(pretrained=pretrained).children())[:-2]),
            "ResNet34"   : lambda : nn.Sequential(*list(resnet34(pretrained=pretrained).children())[:-2]),
            "ResNet50"   : lambda : nn.Sequential(*list(resnet50(pretrained=pretrained).children())[:-2]),
            "Vit"        : lambda : VisionTransformer(vitConfigs['ViT-L_16'], img_size = input_size)}
        
        self.encoder_name = encoder_name
        self.input_size   = input_size
        self.learnSize    = learnSize
        self.coord = coord
        if self.encoder_name not in blocks:
            raise ValueError(f"Unknown encoder_name in FFTNet: {self.encoder_name}")
        self.blocks  = blocks[self.encoder_name]()
        if(self.coord):
            self.blocks = nn.Sequential(nn.Conv2d(5, 64, kernel_size=(11, 11), stride=(4, 4), padding=(2, 2)),
                                        *self.blocks[1:])
        self.z_shape = self.get_shape()
        self.addCoords = AddCoords()
        self.ZConv = nn.Sequential(nn.Conv2d(self.z_shape[0], 10 * self.learnSize, 1),
                                   nn.ReLU(),
                                   nn.Conv2d(10 * self.learnSize, 10 * self.learnSize, 1))

        ZConvSize = 10 * self.learnSize * self.z_shape[1] * self.z_shape[2]

        self.fft = nn.Sequential(nn.Linear(ZConvSize, 20 * self.learnSize),
                                 nn.ReLU(),
                                 nn.Linear(20 * self.learnSize, 20 * self.learnSize),
                                 nn.ReLU(),
                                 nn.Linear(20 * self.learnSize, 2 * self.learnSize)
                                 )
        
    def get_shape(self):
        
        with torch.no_grad():

            if self.coord:
                X = torch.Tensor(1,5,self.input_size,self.input_size)
            else:
                X = torch.Tensor(1,3,self.input_size,self.input_size)
            
            if self.encoder_name == "Vit":
                hiddenSize = first(self.blocks(X))
                return [hiddenSize.shape[-1], 1, 1]
            else:
                Y = nn.Sequential(*self.blocks)(X)
                return Y.shape[1:]                     

    def forward(self, x):

        if self.coord:
            x = self.addCoords(x)
        
        if self.encoder_name == "Vit":
            
            z_last = first(self.blocks(x)).unsqueeze(-1).unsqueeze(-1)            
            features = None
            
        else:
            z_cur = x
            features = [z_cur]
            for block in self.blocks:
                z_next = block(z_cur)
                features.append(z_next)
                z_cur = z_next

            z = last(features)

        zConv = torch.flatten(self.ZConv(z), start_dim=1)
        logit = self.fft(zConv).view(-1, 2, self.learnSize)
       
        return {'logit' : logit}
    
    def getLoss(self, outputs, y):
        
        logit = outputs["logit"]

        # We only learn low freqeuncies of 'y' (label).
        #W, O = self.learnSize // 2, self.learnSize % 2
        #y_low = torch.cat((y[:,:,0:W+O], y[:,:,-W:]), dim = -1)
        
        #weights = get_weight(y_low).to(y_low.device)
    
        #loss = l1_weighted(y_low, logit, weights) + l2_weighted(y_low, logit, weights)

        loss = shift_invariant_fourier_loss(
        y_full=y,
        logit=logit,
        learnSize=self.learnSize,
        max_shifts=None   # oder z.B. 64, falls du es schneller willst
        )
        
        return loss
    
def get_weight(y_low):
    # y_low is the label (type: torch tensor) containing low frequencies of FFT coefs.
    # y_low has shape: Batch*2*learnSize
    m = y_low.shape[-1]
    max_values = y_low.view(-1,m).max(dim=0)[0]
    min_values = y_low.view(-1,m).min(dim=0)[0]

    # We clamp the weight at 10 to prevent extremely large weight values
    weight = torch.minimum(1+1/(max_values-min_values+1e-5), torch.tensor(10))

    return weight

def l1_weighted(y, y_pred, weight):
    return ((y-y_pred).abs() * weight).mean()

def l2_weighted(y, y_pred, weight):
    return ((y-y_pred)**2 * weight).mean()

def shift_invariant_fourier_loss(y_full, logit, learnSize, max_shifts=None):
    """
    This function computes the loss between predicted Fourier coefficients and the
    ground truth in a shift-invariant manner. This means that the choice of the
    starting point of the boundary curve does not affect the loss.

    To achieve this, the loss is first computed between the predicted coefficients
    and the ground truth for a given starting point. Then, the ground truth is
    cyclically shifted to alternative starting points, and the loss is recomputed
    for each shift. In total, up to max_shifts shifts are evaluated. The final loss
    is the minimum over all computed losses.
    Args:
        y_full:  Ground truth Fourier coefficients, shape (B, 2, N_full)
        logit:   predicted low-frequency Fourier coefficients, shape (B, 2, learnSize)
        learnSize: number of learned low frequencies
        max_shifts: if None, test all shifts 0..N_full-1.
                    Otherwise test only this many equally spaced shifts.

    Returns:
        scalar loss
    """

    device = y_full.device
    dtype = y_full.dtype

    B, _, N_full = y_full.shape
    W, O = learnSize // 2, learnSize % 2

    # low frequencies from ground truth
    y_low = torch.cat((y_full[:, :, 0:W+O], y_full[:, :, -W:]), dim=-1)   # (B,2,L)
    L = y_low.shape[-1]

    # complex representation
    y_low_c = torch.complex(y_low[:, 0], y_low[:, 1])     # (B,L)
    logit_c = torch.complex(logit[:, 0], logit[:, 1])     # (B,L)

    # signed frequency indices for the selected low frequencies:
    # [0, 1, 2, ..., W+O-1, -W, ..., -1]
    k_pos = torch.arange(0, W+O, device=device, dtype=dtype)
    k_neg = torch.arange(-W, 0, device=device, dtype=dtype)
    k = torch.cat((k_pos, k_neg), dim=0)                  # (L,)

    # which contour shifts to test
    if max_shifts is None or max_shifts >= N_full:
        shifts = torch.arange(N_full, device=device, dtype=dtype)
    else:
        shifts = torch.linspace(0, N_full - 1, steps=max_shifts, device=device, dtype=dtype)
        shifts = torch.round(shifts).unique()
    
    #for debug reasons we temporarily include the following line
    shifts = torch.tensor([0], device=device, dtype=dtype)

    # phase factors for all shifts and all frequencies
    # shape: (S,L)
    phase = torch.exp(-1j * 2 * torch.pi * shifts[:, None] * k[None, :] / N_full)

    # apply all candidate shifts to the target
    # y_shifted shape: (B,S,L)
    y_shifted = y_low_c[:, None, :] * phase[None, :, :]

    # compare prediction to all shifted targets
    diff = logit_c[:, None, :] - y_shifted                # (B,S,L)

    # keep the same weighting idea as before
    weights = get_weight(y_low).to(device=device, dtype=dtype)   # (L,)

    # split back into real/imag so the loss matches your original implementation
    diff_split = torch.stack((diff.real, diff.imag), dim=2)      # (B,S,2,L)

    l1 = (diff_split.abs() * weights[None, None, None, :]).mean(dim=(2, 3))   # (B,S)
    l2 = ((diff_split ** 2) * weights[None, None, None, :]).mean(dim=(2, 3))  # (B,S)

    loss_per_shift = l1 + l2                                      # (B,S)

    # for each sample: take the best matching start-point shift
    best_loss_per_sample, best_shift_idx = loss_per_shift.min(dim=1)

    return best_loss_per_sample.mean()
            
def get_children(model):
        
    # get children form model!
    children = list(model.children())
    flatt_children = []
    if children == []:
        # if model has no children; model is last child! :O
        return model
    else:
       # look for children from children... to the last child!
       for child in children:
            try:
                flatt_children.extend(get_children(child))
            except TypeError:
                flatt_children.append(get_children(child))
    return flatt_children

if __name__ == "__main__" :
                   
    input_size   = [2, 3, 256, 256]
    encoder_name = ["AlexNet","VGGNet","SqueezeNet","ResNet", "Vit"][0]
    codeSize     = 200
    learnSize    = 41 # hongfei told me odd number is preferred for a technical reason

    x = torch.randn(*input_size).cuda()    
    y = torch.randn(input_size[0], 2, codeSize).cuda()

    net = NETS(encoder_name, 256, learnSize).cuda()

    logit, features = net(x)
    
    print(net.getLoss(logit, y))
    
    
