import random
import numpy as np
import torch
from torch.optim import SGD, Adadelta, Adagrad, Adam, RMSprop

from PIL import Image, ImageFilter, ImageOps, ImageEnhance

import cv2
from torchvision import transforms as T

from skimage.util import random_noise
from skimage import measure
from skimage.transform import AffineTransform, warp

####################################################################
U = random.random
####################################################################
class AddNoise :
    
    def __init__(self, noiseType):
        
        self.noiseType = noiseType
    
    def __call__(self, img):
        
        noiseName, magnitude = self.noiseType
        
        # nothing
        if noiseName == None:
            return img
        
        # gaussian noise
        if noiseName == "gaussian":
            
            img = np.asarray(img)
            
            img = random_noise(img, mode='gaussian', clip = True, var = magnitude)

            img = Image.fromarray(np.uint8(img * 255))
            
            return img
        
        # salt and pepper
        if noiseName == "salt_pepper" :
                        
            img = np.asarray(img)
            
            img = random_noise(img, mode='s&p', clip = True, amount = magnitude)

            img = Image.fromarray(np.uint8(img * 255))             
            
            return img
            
        # gaussian bluir
        if noiseName == "blur":
            return img.filter(ImageFilter.GaussianBlur(radius = magnitude))
        
        # brightness
        if noiseName == "brightness" :
            return ImageEnhance.Brightness(img).enhance(magnitude)
        
        # contrast
        if noiseName == "contrast" :
            return ImageEnhance.Contrast(img).enhance(magnitude)
                    
        # motion blur
        if noiseName == "motion" :
            
            img = np.asarray(img)

            kernel = np.zeros((magnitude, magnitude))
            np.fill_diagonal(kernel, 1/magnitude)

            img = cv2.filter2D(img, -1, kernel)

            img = Image.fromarray(np.uint8(img))
            
            return img        
    
class Affine :
    
    def __init__(self,
                 p = 0.2,
                 scaleR = {"low": 0.9  , "high": 1.2},
                 rotR   = {"low": -0.15, "high": 0.15},
                 transR = {"low": -10  , "high": 10} ):
    
        self.p      = p 
        self.scaleR = scaleR
        self.rotR   = rotR
        self.transR = transR

    def __call__(self, data):
        
        if U() < self.p :
            
            scale       = np.random.uniform(**self.scaleR)
            rotation    = np.random.uniform(**self.rotR)
            translation = np.random.uniform(**self.transR)

            T = AffineTransform(scale       = (scale, scale),
                                rotation    = rotation,
                                translation = (translation, translation))

            image, label = data

            image = warp(image, T, order = 2)
            label = warp(label, T, order = 0)
            
        else:
            image, label = data

        return image, label

class Normalize(object):
    """
    Apply norm to global mea, var
    """
    def __init__(self, task):
        
        self.task = task
    
    def __call__(self, img):
        
        if self.task == "PET":
            return T.Compose([T.ToTensor(),
                              T.Normalize(mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225])])(img)
        
        if self.task in ["ISIC", "RIM_CUP", "RIM_DISC"]:
            return T.Compose([T.ToTensor(),
                              T.Normalize(mean = [0,0,0], std = [1,1,1])])(img)
        
        if self.task == "PROSTATE":
            return torch.tensor(img)
                
class ColorJitter(object):
    """
    Apply color jitter and normalize on the PIL image.
    """
    def __init__(self,
                 brightness = 0.1,
                 contrast   = 0.1,
                 saturation = 0.1,
                 hue        = 0.1,
                 p          = 0.2):
        
        self.brightness = brightness
        self.contrast   = contrast
        self.saturation = saturation
        self.hue        = hue
        self.p          = p
    
    def __call__(self, img):
        
        return T.RandomApply([T.ColorJitter(brightness = self.brightness,
                                            contrast   = self.contrast,
                                            saturation = self.saturation,
                                            hue        = self.hue)], p=self.p)(img)

class GaussianBlur(object):
    """
    Apply Gaussian Blur to the PIL image.
    """
    def __init__(self, p=0.2, radius_min=0.1, radius_max=3.):
        self.p = p
        self.radius_min = radius_min
        self.radius_max = radius_max

    def __call__(self, img):
        
        if U() < self.p : return self.gaussianBlur(img)        
        else            : return img
        
    def gaussianBlur(self, img):
        return img.filter(ImageFilter.GaussianBlur(
            radius=random.uniform(self.radius_min, self.radius_max)))
        

class Solarization(object):
    """
    Apply Solarization to the PIL image.
    """
    def __init__(self, p = 0.2):
        self.p = p

    def __call__(self, image):        
        if U() < self.p : return ImageOps.solarize(image)
        else            : return image
        
        
class RandomFlip(object):
    """
    Apply horizontal | vertial flipping to the tensor image (H,W,C) and tensor label (H,W).
    """    
    def __init__(self, p_flip = 0.2, direction = ["h", "w", "hw"][2]):        
        
        self.p_flip = p_flip
        self.direction = direction
    
    def __call__(self, data):
        
        image, label = data
        
        if (self.direction in ["h", "hw"]) and (U() < self.p_flip):
            
            image = np.flip(image, [0])
            if type(label) == np.ndarray:
                label = np.flip(label, [0])
        
        if (self.direction in ["w", "hw"]) and (U() < self.p_flip):
            
            image = np.flip(image, [0])
            if type(label) == np.ndarray:
                label = np.flip(label, [0])
        
        return (image, label)
    
class Resize(object):
    
    def __init__(self, size = 256):
        
        self.size = size
        
    def __call__(self, data):
        
        image, label = data
        image = cv2.resize(image, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        label = cv2.resize(label, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        
        return (image, label)    
    
class RandomCrop(object):
    
    def __init__(self, crop_size = 256 ):
        
        self.crop_size = crop_size
        
    def __call__(self, data):
        
        def do(_image, _label):
            
            image, label = np.copy(_image), np.copy(_label)

            image, label = self._pad_if_too_small(image, label)

            h, w, c = image.shape

            h_c_min = int(self.crop_size / 2.)
            w_c_min = int(self.crop_size / 2.)
            h_c_max = h - int(self.crop_size / 2.)
            w_c_max = w - int(self.crop_size / 2.)
            
            h_c = np.random.randint(low=h_c_min, high=(h_c_max + 1))
            w_c = np.random.randint(low=w_c_min, high=(w_c_max + 1))
            
            h_start = h_c - int(self.crop_size / 2.)
            w_start = w_c - int(self.crop_size / 2.)
        
            image = image[h_start:(h_start + self.crop_size),
                          w_start:(w_start + self.crop_size),
                          :]
            
            label = label[h_start:(h_start + self.crop_size),
                          w_start:(w_start + self.crop_size)]
            
            return (image, label)
        
        image, label = data
        
        image_cropped, label_cropped = do(image, label)
        
        return image_cropped, label_cropped

    def _pad_if_too_small(self, image, label) :
        
        h, w, c = image.shape
        
        if not (h >= self.crop_size and w >= self.crop_size):
            
            new_h, new_w = max(h, self.crop_size), max(w, self.crop_size)
            
            new_image = np.zeros([new_h, new_w, c], dtype=image.dtype)
            new_label = np.zeros([new_h, new_w],    dtype=label.dtype)
            
            centre_h, centre_w = int(new_h / 2.), int(new_w / 2.)
            h_start, w_start = centre_h - int(h / 2.), centre_w - int(w / 2.)

            new_image[h_start:(h_start + h), w_start:(w_start + w),:] = image
            new_label[h_start:(h_start + h), w_start:(w_start + w)]   = label
                        
        else:
            new_image = image
            new_label = label
            
        return new_image, new_label
    
    
class CenterCrop(object):
    
    def __init__(self, crop_size = 256 ):
        
        self.crop_size = crop_size
        
    def __call__(self, data):
        
        def do(_image, _label):
            
            image, label = np.copy(_image), np.copy(_label)

            image, label = self._pad_if_too_small(image, label)

            h, w, c = image.shape

            h_c_min = int(self.crop_size / 2.)
            w_c_min = int(self.crop_size / 2.)
            h_c_max = h - int(self.crop_size / 2.)
            w_c_max = w - int(self.crop_size / 2.)
            
#             h_c = np.random.randint(low=h_c_min, high=(h_c_max + 1))
#             w_c = np.random.randint(low=w_c_min, high=(w_c_max + 1))
            
            h_c = (h_c_max + h_c_min)//2
            w_c = (w_c_max + w_c_min)//2
            
            h_start = h_c - int(self.crop_size / 2.)
            w_start = w_c - int(self.crop_size / 2.)
        
            image = image[h_start:(h_start + self.crop_size),
                          w_start:(w_start + self.crop_size),
                          :]
            
            label = label[h_start:(h_start + self.crop_size),
                          w_start:(w_start + self.crop_size)]
            
            return (image, label)
        
        image, label = data
        
        image_cropped, label_cropped = do(image, label)
        
        return image_cropped, label_cropped

    def _pad_if_too_small(self, image, label) :
        
        h, w, c = image.shape
        
        if not (h >= self.crop_size and w >= self.crop_size):
            
            new_h, new_w = max(h, self.crop_size), max(w, self.crop_size)
            
            new_image = np.zeros([new_h, new_w, c], dtype=image.dtype)
            new_label = np.zeros([new_h, new_w],    dtype=label.dtype)
            
            centre_h, centre_w = int(new_h / 2.), int(new_w / 2.)
            h_start, w_start = centre_h - int(h / 2.), centre_w - int(w / 2.)

            new_image[h_start:(h_start + h), w_start:(w_start + w),:] = image
            new_label[h_start:(h_start + h), w_start:(w_start + w)]   = label
                        
        else:
            new_image = image
            new_label = label
            
        return new_image, new_label    

def findLargestComponent(label):

    label, num = measure.label(label, return_num=True)
    areas = np.array([(label==(i+1)).sum() for i in range(num)])
    idx = np.argmax(areas)+1
    label = (label==idx).astype(int)
    return label


class Padding(object):

    def __init__(self, pad_size=5):

        self.pad_size = pad_size

    def __call__(self, data):

        image, label = data
        
        origin_size = image.shape[-2:]
        
        image = np.pad(image,(*2*((self.pad_size,self.pad_size),),(0,0)),constant_values=0)
        label = np.pad(label, 2*((self.pad_size,self.pad_size),), constant_values=0)
        
        return (image, label)

class GetFourierCoef(object):
    
    """
    Converts a binary segmentation mask (H, W) into a fixed-length Fourier representation 
    of its contour. The Fourier coefficients are stored as an array of shape (2, K), 
    where row 0 contains the real parts and row 1 the imaginary part. We assume the label 
    image has been padded already.

    The largest connected component is extracted first. Its contour is then normalized
    with respect to the image center and image size, resampled to a fixed number of points,
    and transformed into the Fourier domain. The complex Fourier coefficients are stored
    as a real-valued array of shape (2, vec_len), where the first row contains the real
    parts and the second row contains the imaginary parts.
    """
    
    def __init__(self, vec_len = 200):

        self.vec_len = vec_len
                
    def __call__(self, label):
            
        # We assume the label image has already been padded.
        # label_padded = np.pad(label,
        #                       (self.padding, self.padding),
        #                       constant_values = 0)

        # extract the contour and calculate its FFT.
        # The contour has been "normalized" by subtracting centre of image and devide by size of image.
        # If the label has multiple objects, find_contours will return
        # all contours. We are currently assuming there is only 1 object.
        
        # I embed "findLargestComponent" here.
        label = findLargestComponent(label)
        
        offset = label.shape
        contour = measure.find_contours(label, 0.5, fully_connected='high')[0]
        x,y = (contour[:,0]-offset[0]//2)/offset[0], (contour[:,1]-offset[1]//2)/offset[1]

        FFT_len = len(x)
        x_resample = np.interp(np.linspace(0,FFT_len,self.vec_len), np.linspace(0,FFT_len,FFT_len), x)
        y_resample = np.interp(np.linspace(0,FFT_len,self.vec_len), np.linspace(0,FFT_len,FFT_len), y)
        Z_FFT = np.fft.fft(x_resample+y_resample*1j, norm='ortho')
        label_tensor = np.array([Z_FFT.real, Z_FFT.imag])

        return label_tensor
    
def GET_OPTIMIZER(params, opt_name, learning_rate, weight_decay):
    
    return \
        {"SGD"      : lambda : SGD(params, lr=learning_rate, momentum=0.9, weight_decay=weight_decay),
         "Adadelta" : lambda : Adadelta(params, lr=learning_rate, weight_decay=weight_decay),
         "Adagrad"  : lambda : Adagrad(params, lr=learning_rate, weight_decay=weight_decay),
         "Adam"     : lambda : Adam(params, lr=learning_rate, weight_decay = weight_decay),
         "RMSprop"  : lambda : RMSprop(params, lr=learning_rate, momentum=0.9)}[opt_name]()
    
if __name__ == "__main__" :
        
    from matplotlib.pyplot import imshow
    from matplotlib import pyplot as plt
    #import plotly.express as px
    #import plotly.graph_objects as go
    #import plotly.io as pio
    #pio.renderers.default = 'chrome'
    
    image = Image.open("../data/datasets/ISIC/processed/train/images/ISIC_0000166.jpg")
    label = Image.open("../data/datasets/ISIC/processed/train/masks/ISIC_0000000_segmentation.png")
        
    # TEST NOISE
    ################################ 
    noises = \
        [[None,          None],
         ["gaussian",    0.05],
         ["salt_pepper", 0.5],
         ["blur",        50],
         ["contrast",    1.7],
         ["brightness",  1.2],
         ["motion",      25]]
        
    for noise in noises:
        print(noise)
        addNoise = AddNoise(noise)
        
        out = addNoise(image)
        
        plt.imshow(np.asarray(out))
        plt.axis('off')
        plt.show()
        

        
    # NON SPATIAL TRANSFORMANTION
    ################################    
    image = Normalize("ISIC")(image)
    image = ColorJitter()(image)
    
    image = np.array(image.permute(1,2,0))    
    label = (np.array(label)>0).astype(int)
                        
    # SPATIAL TRANSFORMS
    ################################
    randomFlip = RandomFlip()
    _image, _label = randomFlip((image, label))
    plt.imshow(_image)
    plt.show()
    plt.imshow(_label)
    plt.show()
        
    resize = Resize()
    _image, _label = resize((image, label))
    plt.imshow(_image)
    plt.imshow(_label, alpha = 0.5)
    plt.show()
    
#     randomCrop = RandomCrop(crop_size = 256)
#     _image, _label = randomCrop((_image, _label))
#     plt.imshow(_image)
#     plt.imshow(_label, alpha = 0.5)
#     plt.show()
    
    #affine = Affile()
    #_image, _label = affine((image, label))
    #plt.imshow(_image)
    #plt.imshow(_label, alpha = 0.1)
    #plt.show()    
        
    # FOURIER TRANSFORMS
    ################################    
    #getFourierCoef = GetFourierCoef()
    #label_FFT = getFourierCoef(label)
    
    #contour_resample = np.fft.ifft(label_FFT[0]+1j*label_FFT[1], norm='ortho')        
    #fig = px.imshow(np.pad(image,((10,10),(10,10),(0,0)),constant_values=0))
    #c = np.linspace(0,1,num=len(contour_resample))
    #fig.add_trace(go.Scatter(x=contour_resample.imag,y=contour_resample.real,\
    #                                  mode='markers',marker={"color":c}))
    
    


