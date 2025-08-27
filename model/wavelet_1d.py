import pywt
import torch
import torch.nn.functional as F


def create_wavelet_filter_1d(wave, in_size, out_size, type=torch.float):
    w = pywt.Wavelet(wave)
    dec_lo = torch.tensor(w.dec_lo[::-1], dtype=type)
    dec_hi = torch.tensor(w.dec_hi[::-1], dtype=type)
    rec_lo = torch.tensor(w.rec_lo[::-1], dtype=type).flip(dims=[0])
    rec_hi = torch.tensor(w.rec_hi[::-1], dtype=type).flip(dims=[0])

    dec_filters = torch.zeros(2 * in_size, 1, len(w.dec_lo), dtype=type)
    for i in range(in_size):
        dec_filters[2 * i, 0, :] = dec_lo        # Low-pass filter
        dec_filters[2 * i + 1, 0, :] = dec_hi    # High-pass filter

    rec_filters = torch.zeros(2 * out_size, 1, len(w.rec_lo), dtype=type)
    for i in range(out_size):
        rec_filters[2 * i, 0, :] = rec_lo
        rec_filters[2 * i + 1, 0, :] = rec_hi

    return dec_filters, rec_filters


# 1D wavelet transform
def wavelet_transform_1d(x, filters):
    b, c, l = x.shape
    filter_length = filters.shape[2]
    pad = filter_length // 2 - 1
    x = F.conv1d(x, filters, stride=2, groups=c, padding=pad) # The signal length is halved.
    x = x.reshape(b, c, 2, -1)  # (B, C, 2, L//2)
    return x


# 1D inverse wavelet transform
def inverse_wavelet_transform_1d(x, filters):
    b, c, _, l_half = x.shape
    filter_length = filters.shape[2]
    pad = filter_length // 2 - 1
    x = x.reshape(b, c * 2, l_half)
    x = F.conv_transpose1d(x, filters, stride=2, groups=c, padding=pad)
    return x

