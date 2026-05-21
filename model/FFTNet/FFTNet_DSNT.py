import torch

from toolz         import *
from toolz.curried import *

import torch.nn as nn

from torchvision.models import alexnet, vgg16, resnet34, resnet50

from .common_functions import DSNT, get_targetDist, shift_invariant_fourier_loss, get_weight

try:
    from .ViT import VisionTransformer, CONFIGS as vitConfigs
    from .backbone.drn import drn_d_54 as DResNet54
    from .backbone.drn import drn_c_26 as DResNet26
    from .backbone.drn import drn_a_50 as DResNet50
    from .backbone.drn import drn_d_105 as DResNet105
    from .coordConv import AddCoords
except:
    from ViT import VisionTransformer, CONFIGS as vitConfigs
    from backbone.drn import drn_d_54 as DResNet54
    from backbone.drn import drn_c_26 as DResNet26
    from backbone.drn import drn_a_50 as DResNet50
    from backbone.drn import drn_d_105 as DResNet105
    from coordConv import AddCoords

"""
Implementation of FFTDSNTNet.

This file defines the FFTDSNT-based model used for Fourier coefficient prediction
via heatmap regression and differentiable spatial-to-numerical transformation (DSNT).
"""
class NETS(nn.Module):
    """
    FFTDSNTNet model for predicting Fourier coefficients from images.

    In contrast to FFTNet, this model does not predict Fourier coefficients directly.
    Instead, it first predicts one heatmap per learned Fourier component, extracts
    spatial coordinates from these heatmaps via DSNT, and finally rescales the
    resulting coordinates to obtain Fourier coefficients.

    The model also supports an additional Jensen-Shannon divergence regularization
    term during training, which encourages the predicted heatmaps to match smooth
    Gaussian target distributions centered at the predicted coordinates.

    Note:
        FFTs used in this branch assume norm='ortho'.
    """
    def __init__(self, encoder_name, input_size, learnSize,
                 coord = True,
                 pretrained = False,
                 cov=0.003,
                 lossType = "dice"):
        """
        Initializes FFTDSNTNet.

        Args:
            encoder_name (str): Name of the backbone encoder used for feature extraction.
            input_size (int): Input image size.
            learnSize (int): Number of Fourier coefficients to be learned.
            coord (bool): If True, two coordinate channels are added to the input image.
            pretrained (bool): If True, pretrained encoder weights are used when available.
            cov (float): Variance parameter used for constructing Gaussian target
                         distributions in the JSD regularization.
            lossType (str): Name of the loss type used in getLoss. "dice" uses a standard L1 loss + L2 loss.
                            "shift_invariant" uses the same loss, but in a shift-invariant manner. This 
                            means that in contrast to "dice" the choice of the starting point of the boundary 
                            curve does not affect the loss. Both losses additionaly use the Jensen-Shannon divergence.
        """
        super(NETS, self).__init__()
        # Dictionary of supported encoder backbones. The classification heads are removed
        # so that only the convolutional feature extractor remains.
        blocks = {
            ""
            "AlexNet"    : lambda : nn.Sequential(*alexnet(pretrained=pretrained).features),
            "AlexNet_S"  : lambda : nn.Sequential(*get_children(alexnet(pretrained=pretrained).features)[:-1]),
            "VGGNet"     : lambda : nn.Sequential(*get_children(vgg16(pretrained=pretrained).features)),
            "VGGNet_S"   : lambda : nn.Sequential(*get_children(vgg16(pretrained=pretrained).features)[:-10]),
            "VGGNet_VS"  : lambda : nn.Sequential(*get_children(vgg16(pretrained=pretrained).features)[:-15]),
            "DResNet26"  : lambda : nn.Sequential(*list(DResNet26(pretrained=pretrained).children())[:-2]),
            "DResNet50"  : lambda : nn.Sequential(*list(DResNet50(pretrained=pretrained).children())[:-2]),
            "DResNet54"  : lambda : nn.Sequential(*list(DResNet54(pretrained=pretrained).children())[:-2]),
            "DResNet105" : lambda : nn.Sequential(*list(DResNet105(pretrained=pretrained).children())[:-2]),            
            "ResNet"     : lambda : nn.Sequential(*list(resnet50(pretrained=pretrained).children())[:-2]),
            "ResNet50"   : lambda : nn.Sequential(*list(resnet50(pretrained=pretrained).children())[:-2]),
            "ResNet34"   : lambda : nn.Sequential(*list(resnet34(pretrained=pretrained).children())[:-2]),
            "Vit"        : lambda : VisionTransformer(vitConfigs['ViT-L_16'], img_size = input_size)}
        
        self.encoder_name = encoder_name
        self.input_size   = input_size
        self.learnSize    = learnSize
        self.coord        = coord
        self.addCoords    = AddCoords()
        self.lossType     = lossType
        if self.encoder_name not in blocks:
            raise ValueError(f"Unknown encoder_name in FFTDSNTNet: {self.encoder_name}")
        self.blocks       = blocks[self.encoder_name]()
        self.cov          = cov
        # If coordinate channels are enabled, replace the first convolutional layer so
        # that the encoder can process 5-channel input (RGB + x/y coordinate channels)
        # instead of the original 3-channel input.
        if self.coord:
            if self.encoder_name in ["DResNet105", "DResNet54"]:
                tmp = self.blocks[0][0]
            else :
                tmp = self.blocks[0]
                
            self.blocks = nn.Sequential(nn.Conv2d(5, tmp.out_channels, kernel_size=tmp.kernel_size,
                                        stride=tmp.stride, padding=tmp.padding, dilation=tmp.dilation,
                                        groups=tmp.groups, padding_mode=tmp.padding_mode),
                                        *self.blocks[1:])
        # Determine the shape of the encoder output feature map in order to configure
        # the subsequent heatmap upsampling branch.
        c,m,n = self.get_shape()
        # Transposed convolution used to generate one heatmap per learned Fourier
        # component from the encoder feature representation.
        self.upsample_kernelSize = 12
        self.hm_outSize = (m-1)*self.upsample_kernelSize//2+self.upsample_kernelSize
        self.upsample = torch.nn.ConvTranspose2d(c,learnSize,self.upsample_kernelSize,
                                                  stride=self.upsample_kernelSize//2)
        # Initial analytical scaling factors used to map DSNT coordinates to the
        # magnitude range of Fourier coefficients. These values are later refined
        # on the training set via initialize_Scale().
        DSNT_Scale = torch.ones(learnSize)
        DSNT_Scale[1:learnSize//2+1] = 2*(torch.pi)/torch.arange(1,learnSize//2+1)
        DSNT_Scale[learnSize//2+1: ] = 2*(torch.pi)/(learnSize//2+1-torch.arange(1,learnSize//2+1))
        DSNT_Scale[0] = 4
        # KL divergence is used as part of the Jensen-Shannon divergence regularization.
        self.KLDiv = torch.nn.KLDivLoss(reduction='batchmean')

        # Precompute the normalized spatial grid used for DSNT and for constructing
        # Gaussian target distributions in the JSD regularization.
        y,x = torch.meshgrid(torch.linspace(-1,1,self.hm_outSize),
                             torch.linspace(-1,1,self.hm_outSize),
                             indexing="ij" )
        pos = torch.dstack((x,y))
        x_lin = torch.linspace(-1,1,self.hm_outSize)
        # Store non-trainable tensors as buffers so that they automatically move with
        # the model across devices, while not being treated as learnable parameters.
        self.register_buffer("x", x_lin, persistent=False)
        self.register_buffer("pos", pos, persistent=False)
        self.register_buffer("DSNT_Scale", DSNT_Scale, persistent=False)
        
    def get_shape(self):
        """
        Computes the shape of the encoder output feature map.

        A dummy input tensor with the same spatial size as the real input is passed
        through the encoder in order to determine the output dimensions. This is used
        during initialization to configure subsequent layers such as the heatmap
        upsampling branch.

        Returns:
            list or torch.Size:
                The encoder output shape without the batch dimension, typically
                (channels, height, width).

                For Vision Transformer backbones, the output is treated as a latent
                feature representation of shape (hidden_dim, 1, 1).
        """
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
        """
        Forward pass of FFTDSNTNet.

        The input image is first processed by the encoder backbone to obtain a latent
        feature representation. From this representation, the network predicts one
        heatmap per learned Fourier component. Each heatmap is normalized with a
        spatial softmax and converted into a coordinate via DSNT. Finally, the
        predicted coordinates are rescaled to obtain Fourier coefficients.

        Args:
            x (Tensor): Input image tensor of shape (batch, channels, H, W).

        Returns:
            dict:
                - "logit": Predicted Fourier coefficients of shape (batch, 2, learnSize)
                - "hm": Predicted normalized heatmaps of shape (batch, learnSize, H', W')
                - "centres": DSNT coordinates of shape (batch, 2, learnSize)
                - "embeded": Final encoder feature map, mainly used for receptive field 
                analysis.
        """
        if self.coord:
            x = self.addCoords(x)
        
        if self.encoder_name == "Vit":
            
            z = first(self.blocks(x)).unsqueeze(-1).unsqueeze(-1)            
            features = None
            
        else:
            z_cur = x
            features = [z_cur]
            for block in self.blocks:
                z_next = block(z_cur)
                features.append(z_next)
                z_cur = z_next

            z = last(features)

        y = self.upsample(z) # heatmap predictions, with size Batch*learnSize*input_Size*input_Size
        b,c,h,w = y.shape
        hm = torch.nn.functional.softmax(y.reshape(b,c,h*w),dim=2).reshape(b,c,h,w)
        p = DSNT(hm, self.x)
        logit = p*self.DSNT_Scale.tile((2,1))
       
        return {"logit" : logit, "hm" : hm, 'centres' : p, "embeded" : z}
    
    def getLoss(self, outputs, y, lamb=1):
        """
        Computes the training loss for FFTDSNTNet.

        The loss consists of two parts:

        1. A Fourier reconstruction loss between the predicted Fourier
        coefficients and the ground-truth coefficients.

        Two loss types are supported:
        - "dice": uses a standard weighted L1 + L2 loss.
        - "shift_invariant": uses the same loss in a shift-invariant manner.
          In contrast to "dice", the choice of the starting point of the
          boundary curve does not affect the loss.

        2. A Jensen-Shannon divergence (JSD) regularization term that 
        encourages the predicted heatmaps to resemble smooth Gaussian 
        target distributions centered at the predicted DSNT coordinates.

        The predicted coordinates are detached before constructing the target
        distribution, so the JSD term regularizes the shape of the heatmaps
        without directly optimizing the predicted coordinate values.

        The JSD regularization term is independent of the selected lossType.
        The JSD term itself is not shift-invariant.

        Args:
            outputs (dict): Model outputs containing:
                - "hm": predicted heatmaps
                - "logit": predicted Fourier coefficients
                - "centres": predicted DSNT coordinates
            y (Tensor): Ground-truth Fourier coefficients of shape (batch, 2, full_num_coeffs).
            lamb (float): Weight of the JSD regularization term.

        Returns:
            Tensor: Scalar total loss consisting of Fourier loss + lamb * JSD.
        """
        hm, logit, p = outputs['hm'], outputs['logit'], outputs['centres'].detach()

        if(self.lossType == "dice"):
            # First calculate loss
            # Extract the low-frequency Fourier coefficients used for learning
            W, O = self.learnSize // 2, self.learnSize % 2
            y_low = torch.cat((y[:,:,0:W+O], y[:,:,-W:]), dim = -1)

            # This is the old weighted Fourier loss
            weights = get_weight(y_low)
            loss1 = l1_weighted(y_low, logit, weights) + l2_weighted(y_low, logit, weights)

            #temporary
            loss_new = shift_invariant_fourier_loss(
            y_full=y,
            logit=logit,
            learnSize=self.learnSize,
            max_shifts=None
            )
            print(f"Not used shift-invariant Loss = {loss_new}")

        elif(self.lossType == "shift_invariant"):
            # This is the shift-invariant Fourier loss
            loss1 = shift_invariant_fourier_loss(
            y_full=y,
            logit=logit,
            learnSize=self.learnSize,
            max_shifts=None
            )
        
        else:
            #temporary
            print(f"Raising an error due to unknown lossType: {self.lossType}")
            raise ValueError(f"Unknown lossType in FFTDSNTNet: {self.lossType}. Note: LossType lovasz does not work in FFTDSNTNet.")
        
        # Second calculate JS Divergence regularization
        # Construct Gaussian target heatmaps from the predicted DSNT coordinates
        # and compare them to the predicted heatmaps via Jensen-Shannon divergence
        target_dist = get_targetDist(p, self.pos, num_points=self.hm_outSize, cov=self.cov)
        b,c,h,w = hm.shape
        m = (target_dist+hm+1e-8)/2
        JS_Div = self.KLDiv(torch.log(hm+1e-8).reshape(b*c,h,w),m.reshape(b*c,h,w))/2+\
                 self.KLDiv(torch.log(target_dist+1e-8).reshape(b*c,h,w),m.reshape(b*c,h,w))/2
        
        # Optional debug block for loss inspection and self-consistency checks.
        debug = False
        if debug:
            print("=== getLoss DEBUG ===")
            print(f"lossType = {self.lossType}")
            print("hm shape:", hm.shape)
            print("logit shape:", logit.shape)
            print("y shape:", y.shape)
            print(f"loss1 = {loss1.item():.6f}")
            print(f"JS_Div = {JS_Div.item():.6f}")
            print(f"total = {(loss1 + lamb * JS_Div).item():.6f}")

            # self-consistency test:
            # if prediction equals extracted low frequencies from y,
            # the shift-invariant loss should be close to 0
            W = self.learnSize // 2
            extra = self.learnSize % 2
            y_low = torch.cat((y[:, :, 0:W + extra], y[:, :, -W:]), dim=-1)

            perfect_loss = shift_invariant_fourier_loss(
                y_full=y,
                logit=y_low,
                learnSize=self.learnSize,
                max_shifts=None
            )
            print(f"perfect self-consistency loss = {perfect_loss.item():.6f}")

            print("logit min/max:", logit.min().item(), logit.max().item())
            print("y min/max:", y.min().item(), y.max().item())
            print("=====================")
        
        return loss1 + lamb*JS_Div

    def getLogit(self, hm):
        """
        Converts heatmaps into Fourier coefficients.

        This function applies DSNT to extract spatial coordinates from the predicted
        heatmaps and then rescales these coordinates to obtain Fourier coefficients.

        Args:
            hm (Tensor): Normalized heatmaps of shape (batch, learnSize, H, W).

        Returns:
            Tensor: Predicted Fourier coefficients of shape (batch, 2, learnSize).
        """
        p = DSNT(hm, self.x)
        logit = p*self.DSNT_Scale.tile((2,1))
        return logit
    
    def initialize_Scale(self, dataLoader):
        """
        Initializes the scaling factors used to map DSNT coordinates to Fourier coefficients.

        This function estimates appropriate scaling values from the training data by
        analyzing the magnitude of the ground-truth Fourier coefficients. Specifically,
        it computes the maximum absolute value for each learned frequency across the
        dataset and uses these values to initialize DSNT_Scale.

        Args:
            dataLoader (DataLoader): Training data loader providing (image, label, name) tuples.

        Notes:
            - Only low-frequency Fourier coefficients (as used during training) are considered.
            - The scale is computed on the CPU for efficiency and numerical stability.
            - A factor of 1.2 is applied as a safety margin to slightly overestimate the range.
            - The resulting scale is copied to the model buffer DSNT_Scale.
        """
        target_device = self.DSNT_Scale.device
        scale = torch.zeros_like(self.DSNT_Scale, device='cpu')

        # Compute scaling factors based on dataset statistics
        for imgs,labels,names in dataLoader:
            cropped_labels = cropFFT(labels, self.learnSize)
            cropped_labels = cropped_labels.reshape(-1,cropped_labels.shape[-1])

            # Track maximum absolute value per frequency across the dataset
            scale = torch.maximum(cropped_labels.abs().max(dim=0)[0], scale)

        # Apply a safety margin to avoid underestimating the scale
        scale = 1.2*scale

        # Copy the computed scale back to the model buffer
        self.DSNT_Scale.copy_(scale.to(target_device))

def cropFFT(y, learnSize):
    """
    Extracts the low-frequency Fourier coefficients from a full set of coefficients.

    This function selects the first and last frequency components along the last
    dimension, corresponding to the lowest frequencies in a centered FFT
    representation.

    Args:
        y (Tensor): Full Fourier coefficients of shape (..., N).
        learnSize (int): Number of low-frequency coefficients to retain.

    Returns:
        Tensor: Cropped Fourier coefficients of shape (..., learnSize),
                containing only the selected low-frequency components.

    Notes:
        - The FFT is assumed to be ordered such that low frequencies are located
          at the beginning and end of the coefficient vector.
        - If learnSize is odd, one additional coefficient is taken from the
          beginning.
    """
    W, O = learnSize // 2, learnSize % 2
    y_low = torch.cat((y[...,0:W+O], y[...,-W:]), dim = -1)
    return y_low

def l1_weighted(y, y_pred, weight):
    """
    Computes a weighted L1 loss between ground truth and prediction.

    This function calculates the element-wise absolute difference between
    the target values (y) and the predicted values (y_pred), multiplies
    it with a given weight tensor, and returns the mean over all elements.

    It was originally used as the loss function for Fourier coefficient
    regression before introducing the shift-invariant Fourier loss.
    The new shift-invariant Fourier loss performs the same computation internally.
    The function is kept for reproducibility and comparison with the
    previous loss formulation.

    Args:
        y (Tensor): Ground truth tensor (e.g., Fourier coefficients).
        y_pred (Tensor): Predicted tensor with the same shape as y.
        weight (Tensor): Element-wise weighting tensor (same shape as y),
                         typically used to emphasize certain frequencies.

    Returns:
        Tensor: Scalar tensor representing the weighted L1 loss.
    """
    return ((y-y_pred).abs() * weight).mean()

def l2_weighted(y, y_pred, weight):
    """
    Computes a weighted L2 loss (mean squared error) between ground truth and prediction.

    This function calculates the element-wise squared difference between
    the target values (y) and the predicted values (y_pred), applies an
    element-wise weighting, and returns the mean over all elements.

    It was used in earlier experiments in combination to the weighted
    L1 loss for Fourier coefficient regression. The new shift-invariant Fourier loss 
    performs the same computation internally. The function is retained
    for comparison with previous loss formulations.

    Args:
        y (Tensor): Ground truth tensor (e.g., Fourier coefficients).
        y_pred (Tensor): Predicted tensor with the same shape as y.
        weight (Tensor): Element-wise weighting tensor (same shape as y),
                         typically used to emphasize specific frequencies.

    Returns:
        Tensor: Scalar tensor representing the weighted L2 loss.
    """
    return ((y-y_pred)**2 * weight).mean()
            
def get_children(model):
    """
    Recursively extracts all child modules of a PyTorch model and returns
    them as a flattened list.

    This utility function traverses the module hierarchy using
    `model.children()` and collects all nested submodules, regardless of
    their depth in the architecture.

    If the given model has no children (i.e., it is a leaf module),
    the module itself is returned.

    This function can be useful for debugging, inspecting model structure,
    or applying operations to specific layer types (e.g., BatchNorm layers).

    Args:
        model (nn.Module): PyTorch model or submodule.

    Returns:
        list or nn.Module:
            - A flat list of all child modules if the model has submodules.
            - The model itself if it is a leaf node.
    """
        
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
    encoder_name = "DResNet"
    codeSize     = 71
    learnSize    = 21 

    x = torch.randn(*input_size).cuda()
    y = torch.randn(input_size[0], 2, codeSize).cuda()

    net = NETS(encoder_name, 256, learnSize).cuda()

    output = net(x)
    
    hm = output["hm"]
    print(hm.shape)
    # print(net.getLoss(logit, y))
    

