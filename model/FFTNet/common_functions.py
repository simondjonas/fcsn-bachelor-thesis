import torch

def DSNT(hm, x):
        x_coord = torch.matmul(hm,x).sum(dim=-1)
        y_coord = torch.matmul(x,hm).sum(dim=-1)
        p = torch.cat((x_coord.unsqueeze(1),y_coord.unsqueeze(1)),dim=1)
        return p

def get_targetDist(means, pos, num_points=256, cov=0.003):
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

def get_weight(y_low):
    # y_low is the label (type: torch tensor) containing low frequencies of FFT coefs.
    # y_low has shape: Batch*2*learnSize
    m = y_low.shape[-1]
    max_values = y_low.view(-1,m).max(dim=0)[0]
    min_values = y_low.view(-1,m).min(dim=0)[0]

    # We clamp the weight at 10 to prevent extremely large weight values
    weight = torch.minimum(1+1/(max_values-min_values+1e-5), torch.tensor(10))

    return weight