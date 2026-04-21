import torch

def DSNT(self, hm, x):
        x_coord = torch.matmul(hm,x).sum(dim=-1)
        y_coord = torch.matmul(x,hm).sum(dim=-1)
        p = torch.cat((x_coord.unsqueeze(1),y_coord.unsqueeze(1)),dim=1)
        return p

def get_targetDist(self, means, pos, num_points=256, cov=0.003):
        means = means.clone()
        means = means.permute(0,2,1)
        b,l,_ = means.shape
        means = means.reshape(b,l,1,1,2)    
        dist = pos-means
        tmp = -0.5*dist**2/cov
        tmp = tmp.sum(dim=-1)
        rv = torch.exp(tmp)
        rv_sums = rv.reshape(-1, num_points**2).sum(dim=-1).reshape(b,l,1,1)
        rv = rv/(rv_sums+1e-8)
        return rv