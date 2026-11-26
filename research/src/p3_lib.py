"""
Phase 3 toolkit (METHODS §4b; DECISION_LOG D24–D25).

P3Net wraps a DenseNetCXR without changing its weights unless an edit asks for it:
  * input_std   (E6a)  masked per-image standardisation of the lung box, mapped to
                       train-population averages; parameter-free layer before conv0.
  * norm0_inst  (E6b)  per-image, per-channel standardisation at norm0's input,
                       made exact by splitting conv0's output into
                       h = P + B, with P = conv0(x*M) (linear in box pixels) and
                       B = conv0(M-1) (mask only). With C = conv0(M) and s_k = DC gain
                       of filter k, P~ = (P - mu_k/s_k * C)/sd_k (mu, sd over interior
                       positions, whose receptive field lies fully inside the box) is
                       exactly invariant to x_box -> a*x_box + b (a>0), edges included.
                       h_new = S_k*P~ + (M_k/s_k)*C + B, with (M_k, S_k) the train-
                       population averages of (mu_k, sd_k); then norm0 as stored.
  * zero_dc_conv0(...) (E6c) weight edit: remove each conv0 filter's DC component.
  * capture            returns feature maps at transition1/2/3 and norm5 (E4).
  * local_pool  (E5c)  for selected norm5 channels, mean of the top 10% lung-mask
                       positions instead of global average pooling.
  * bg_fill     (E7b)  replace the black background by a smooth extrapolation of the
                       (possibly standardised) lung box (normalised convolution), so the
                       box edges and the background no longer carry box geometry.
  * mask_pool   (E7a)  norm5 average pooling over lung-mask positions only, followed by a
                       per-channel affine map (train, label-free) back to the GAP scale.
The lung mask is derived from the input itself: pixels > 0 in the uint8 cache,
i.e. x > -1 after Normalize([0.5],[0.5]).
"""
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from wsp_lib import to_tensor, BUDGET

DEPTHS = ("transition1", "transition2", "transition3", "norm5")
EPS = 1e-5


def lung_mask(x):
    return (x > -1 + 1e-3).float()


def resize_mask(m, hw):
    return (F.adaptive_avg_pool2d(m, hw) >= 0.5).float()


class P3Net(nn.Module):
    def __init__(self, base, input_std=None, norm0_inst=None, local_pool=None, bg_fill=False, mask_pool=None):
        """input_std: (m, S) floats in x units. norm0_inst: (M_pop, S_pop) tensors [64].
        local_pool: (channel index LongTensor, scale FloatTensor) for norm5 channels."""
        super().__init__()
        self.base = base
        self.input_std = input_std
        self.norm0_inst = norm0_inst
        self.local_pool = local_pool
        self.bg_fill = bg_fill
        self.mask_pool = mask_pool          # None, or (mu_mask, sd_mask, mu_gap, sd_gap) tensors [1024]

    # ---------------------------------------------------------------- pieces
    def standardise_input(self, x, m):
        mu_t, sd_t = self.input_std
        n = m.sum((2, 3), keepdim=True)
        ok = n > 0
        n = n.clamp_min(1)
        mu = (x * m).sum((2, 3), keepdim=True) / n
        sd = (((x - mu) ** 2 * m).sum((2, 3), keepdim=True) / n).sqrt().clamp_min(1e-3)
        z = (x - mu) / sd * sd_t + mu_t
        return torch.where((m > 0) & ok, z, x)

    def conv0_instance(self, x, m):
        """E6b: returns the standardised conv0 output (see module docstring)."""
        mu_t, sd_t = self.norm0_inst
        conv = self.base.features.conv0
        W = conv.weight
        cv = lambda t: F.conv2d(t, W, None, conv.stride, conv.padding)
        P, B, C = cv(x * m), cv(m - 1.0), cv(m)
        ones = torch.ones_like(W[:1])
        inner = (F.conv2d(m, ones, None, conv.stride, conv.padding) >= W[0].numel() - 0.5).float()
        s = W.sum((1, 2, 3)).view(1, -1, 1, 1)
        n = inner.sum((2, 3), keepdim=True)
        ok = n > 0
        n = n.clamp_min(1)
        mu = (P * inner).sum((2, 3), keepdim=True) / n
        sd = (((P - mu) ** 2 * inner).sum((2, 3), keepdim=True) / n).sqrt().clamp_min(1e-6)
        Pn = (P - mu / s * C) / sd
        h_new = sd_t.view(1, -1, 1, 1) * Pn + (mu_t.view(1, -1, 1, 1) / s) * C + B
        return torch.where(ok, h_new, P + B)

    @staticmethod
    def fill_background(x, m, sigma=6.0):
        """Normalised convolution at 1/4 resolution: bg = blur(x*M)/blur(M); far from the
        box (blur(M) ~ 0) the box mean is used. Box pixels are unchanged, except a 2-px
        border strip (dark outline / ringing at the box edges of the expert exports), which
        is filled as background."""
        m = 1 - F.max_pool2d(1 - m, 5, 1, 2)                                 # erode the box by 2 px
        n = m.sum((2, 3), keepdim=True).clamp_min(1)
        mu = (x * m).sum((2, 3), keepdim=True) / n
        xs, ms = F.avg_pool2d(x * m, 4), F.avg_pool2d(m, 4)
        r = int(3 * sigma)
        g = torch.exp(-torch.arange(-r, r + 1, dtype=torch.float32) ** 2 / (2 * sigma ** 2))
        g = (g / g.sum()).view(1, 1, 1, -1)
        blur = lambda t: F.conv2d(F.conv2d(t, g, padding=(0, r)), g.transpose(2, 3), padding=(r, 0))
        num, den = blur(xs), blur(ms)
        w = (den / 0.05).clamp(max=1.0)                                     # confidence of the extrapolation
        fill = w * num / den.clamp_min(1e-6) + (1 - w) * mu
        fill = F.interpolate(fill, size=x.shape[-2:], mode="bilinear", align_corners=False)
        ok = m.sum((2, 3), keepdim=True) > 100                              # empty mask: leave the image as is
        return torch.where((m > 0) | ~ok, x, fill)

    def features(self, x, capture=False, stop=None):
        m = lung_mask(x)
        if self.input_std is not None:
            x = self.standardise_input(x, m)
        if self.bg_fill:
            x = self.fill_background(x, m)
        maps = {}
        for name, mod in self.base.features.named_children():
            if name == "conv0" and self.norm0_inst is not None:
                x = self.conv0_instance(x, m)
            else:
                x = mod(x)
            if capture and name in DEPTHS:
                maps[name] = x
            if stop is not None and name == stop:
                break
        return x, m, maps

    def pool(self, f5, m):
        g = self.base.pool(f5).flatten(1)
        if self.mask_pool is not None:
            m5 = resize_mask(m, f5.shape[-2:])
            n = m5.sum((2, 3))
            gm = (f5 * m5).sum((2, 3)) / n.clamp_min(1)
            mu_m, sd_m, mu_g, sd_g = self.mask_pool
            g = torch.where(n > 0, (gm - mu_m) / sd_m * sd_g + mu_g, g)
        if self.local_pool is None:
            return g
        idx, scale = self.local_pool
        m5 = resize_mask(m, f5.shape[-2:]).flatten(2)                       # B,1,P
        a = f5[:, idx].flatten(2)                                           # B,|S|,P
        a = a.masked_fill(m5 == 0, float("-inf"))
        k = torch.clamp((m5.sum(-1) * 0.1).ceil().long(), min=1)            # B,1
        srt = a.sort(-1, descending=True).values
        ar = torch.arange(srt.shape[-1]).view(1, 1, -1)
        sel = (ar < k.unsqueeze(-1)).float()
        top = (srt.nan_to_num(neginf=0.0) * sel).sum(-1) / k.float()
        has = (m5.sum(-1) > 0).float()                                      # empty mask -> keep GAP
        g = g.clone()
        g[:, idx] = has * top * scale + (1 - has) * g[:, idx]
        return g

    def forward(self, x, capture=False):
        f5, m, maps = self.features(x, capture)
        g = self.pool(f5, m)
        logit = self.base.classifier(g).squeeze(1)
        return (logit, g, maps, m) if capture else logit


@torch.no_grad()
def predict(net, cache, idx, bs=16, role=None, transform=None):
    net.eval()
    out = []
    for s in range(0, len(idx), bs):
        a = cache[idx[s:s + bs]]
        if transform is not None:
            a = transform(a)
        out.append(net(to_tensor_f(a)).numpy())
    if role:
        BUDGET.add(role, len(idx))
    return np.concatenate(out) if out else np.zeros(0)


def to_tensor_f(a):
    """uint8 or float [0,255] array -> x in [-1,1] (same as wsp_lib.to_tensor)."""
    if a.dtype == np.uint8:
        return to_tensor(a)
    x = torch.from_numpy(a.astype(np.float32) / 255.0)
    return ((x - 0.5) / 0.5).unsqueeze(1)


@torch.no_grad()
def bn_recalibrate(net, cache, idx, bs=16):
    """Label-free re-estimation of every BatchNorm's running statistics through the
    *wrapped* network (so input/norm0 edits are seen by the recalibration)."""
    bns = [m for m in net.modules() if isinstance(m, nn.BatchNorm2d)]
    saved = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    net.eval()
    for m in bns:
        m.train()
    for s in range(0, len(idx), bs):
        net.features(to_tensor(cache[idx[s:s + bs]]))
    for m, mo in zip(bns, saved):
        m.momentum = mo
    net.eval()
    BUDGET.add("train", len(idx))
    return net


# ------------------------------------------------------------------ population statistics (label-free, train)
def input_population_stats(cache, idx):
    mus, sds = [], []
    for i in idx:
        x = cache[i].astype(np.float32) / 127.5 - 1
        m = cache[i] > 0
        if m.sum() > 100:
            mus.append(x[m].mean()); sds.append(x[m].std())
    return float(np.mean(mus)), float(np.mean(sds))


@torch.no_grad()
def norm0_population_stats(base, cache, idx, bs=32):
    """Train-population averages (label-free) of the interior mean / sd of P = conv0(x*M)."""
    conv = base.features.conv0
    W = conv.weight
    ones = torch.ones_like(W[:1])
    mu_acc, sd_acc, n = 0, 0, 0
    for s in range(0, len(idx), bs):
        x = to_tensor(cache[idx[s:s + bs]])
        m = lung_mask(x)
        P = F.conv2d(x * m, W, None, conv.stride, conv.padding)
        inner = (F.conv2d(m, ones, None, conv.stride, conv.padding) >= W[0].numel() - 0.5).float()
        cnt = inner.sum((2, 3))
        keep = cnt[:, 0] > 100
        if keep.sum() == 0:
            continue
        mu = (P * inner).sum((2, 3)) / cnt.clamp_min(1)
        sd = (((P - mu[..., None, None]) ** 2 * inner).sum((2, 3)) / cnt.clamp_min(1)).sqrt()
        mu_acc = mu_acc + mu[keep].sum(0); sd_acc = sd_acc + sd[keep].sum(0); n += int(keep.sum())
    return mu_acc / n, sd_acc / n


def zero_dc_conv0(base, cache, idx):
    """E6c: W_k <- W_k - mean(W_k); norm0.running_mean shifted by the removed DC term
    times the mean train input (label-free). Returns an edited deep copy."""
    b = copy.deepcopy(base)
    W = b.features.conv0.weight.data
    s = W.sum((1, 2, 3))                                                    # DC gain per filter
    W -= W.mean((1, 2, 3), keepdim=True)
    xbar = float(np.mean([cache[i].astype(np.float32).mean() / 127.5 - 1 for i in idx]))
    b.features.norm0.running_mean.data -= s * xbar
    return b


# ------------------------------------------------------------------ perturbations (uint8 domain, inside the lung box)
def _box(a):
    return a > 0


def global_transform(kind, val, ref=None):
    """Returns f(batch uint8) -> float batch in [0,255]; background (0) untouched."""
    def f(a):
        a = a.astype(np.float32)
        out = a.copy()
        for i in range(len(a)):
            m = _box(a[i])
            if m.sum() < 100:
                continue
            v = a[i][m]
            if kind == "contrast":
                v = (v - v.mean()) * val + v.mean()
            elif kind == "brightness":
                v = v + val
            elif kind == "gamma":
                v = 255.0 * (v / 255.0) ** val
            elif kind == "missing_window":                                  # map into the NA-view range (D24a)
                mu_na, sd_na = ref
                v = (v - v.mean()) / max(v.std(), 1e-3) * sd_na + mu_na
            out[i][m] = np.clip(v, 1, 255)                                  # stay inside the box mask
        return out
    return f


def add_blob(a, cy, cx, sigma=16.0, amp=25.0):
    """Synthetic localized opacity: smooth Gaussian brightening inside the lung box."""
    yy, xx = np.mgrid[:a.shape[0], :a.shape[1]]
    g = amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma ** 2))
    out = a.astype(np.float32)
    m = a > 0
    out[m] = np.clip(out[m] + g[m], 1, 255)
    return out


@torch.no_grad()
def mask_pool_stats(base, cache, idx, bs=16):
    """Train (label-free) per-channel mean/SD of GAP and of mask-only pooled norm5 features."""
    net = P3Net(base)
    G, Mk = [], []
    for s in range(0, len(idx), bs):
        f5, m, _ = net.features(to_tensor(cache[idx[s:s + bs]]))
        m5 = resize_mask(m, f5.shape[-2:])
        n = m5.sum((2, 3))
        keep = n[:, 0] > 0
        G.append(net.base.pool(f5).flatten(1)[keep]); Mk.append(((f5 * m5).sum((2, 3)) / n.clamp_min(1))[keep])
    G, Mk = torch.cat(G), torch.cat(Mk)
    return Mk.mean(0), Mk.std(0).clamp_min(1e-6), G.mean(0), G.std(0)


def erode_box(a, px):
    """Geometry perturbation: remove a px-wide strip at the box borders (content kept inside)."""
    from scipy import ndimage
    out = a.astype(np.float32).copy()
    for i in range(len(a)):
        m = a[i] > 0
        if m.sum() < 100:
            continue
        keep = ndimage.binary_erosion(m, iterations=px)
        out[i][m & ~keep] = 0
    return out
