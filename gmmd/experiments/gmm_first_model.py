"""Teacher-free RGB conditional GMM; exact likelihood, full backbone gradients."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from gmmd.experiments.transition_student import Block, component_log_prob


class Student(nn.Module):
    def __init__(self, k, width=32, rank=4):
        super().__init__()
        self.k, self.rank = k, rank
        self.b0 = Block(7, width)
        self.b1 = Block(width, 2*width)
        self.b2 = Block(2*width, 3*width)
        self.mid = Block(3*width, 4*width)
        self.u2 = Block(7*width, 3*width)
        self.u1 = Block(5*width, 2*width)
        self.u0 = Block(3*width, width)
        self.head = nn.Conv2d(width, k*(6+3*rank), 1)
        self.logits = nn.Linear(4*width, k)
        nn.init.normal_(self.head.weight, std=.0005)
        nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.logits.weight)
        nn.init.zeros_(self.logits.bias)

    def forward(self, state, times):
        fixed = torch.cat([state, times[:, :, None, None].expand(-1,-1,*state.shape[-2:])], 1)
        a = self.b0(fixed)
        b = self.b1(F.avg_pool2d(a, 2))
        c = self.b2(F.avg_pool2d(b, 2))
        h = self.mid(F.avg_pool2d(c, 2))
        weights = self.logits(h.mean((2,3))).log_softmax(1)
        up = lambda x, y: F.interpolate(x, size=y.shape[-2:], mode='bilinear', align_corners=False)
        z = self.u2(torch.cat([up(h,c),c],1))
        z = self.u1(torch.cat([up(z,b),b],1))
        z = self.u0(torch.cat([up(z,a),a],1))
        raw = self.head(z).reshape(len(z), self.k, 6+3*self.rank, *z.shape[-2:])
        means = raw[:,:,:3].flatten(2)
        variance = torch.exp(6*torch.tanh(raw[:,:,3:6]/3)).flatten(2)
        factors = .05*raw[:,:,6:].reshape(len(z),self.k,self.rank,3,*z.shape[-2:])
        factors = factors.flatten(3).transpose(-1,-2)
        return weights, means, variance, factors


def nll(target, parameters):
    """Unmodified conditional maximum likelihood, divided by native dimension."""
    weights, means, variance, factors = parameters
    return -torch.logsumexp(component_log_prob(target,means,variance,factors)+weights.double(),1)/target.shape[-1]


def initialize_from_samples(model, samples):
    """Training-only color clustering breaks head symmetry; no oracle parameters.

    This is initialization, not dimensionality reduction of the modeled density.
    Every native coordinate remains in both likelihood and sampling.
    """
    from sklearn.cluster import KMeans
    x = np.asarray(samples, np.float32)
    assert x.ndim == 4 and x.shape[1] == 3 and len(x) >= model.k
    colors = x.mean((2,3))
    clustering = KMeans(model.k,n_init=10,random_state=1130).fit(colors)
    centers = clustering.cluster_centers_
    variances = []
    for j in range(model.k):
        subset = x[clustering.labels_ == j]
        if not len(subset):
            subset = x
        variances.append(np.square(subset-centers[j,:,None,None]).mean((0,2,3)))
    variance = np.clip(variances,.003,100.)
    probability = (np.bincount(clustering.labels_,minlength=model.k)+1.)/(len(x)+model.k)
    with torch.no_grad():
        bias = model.head.bias.reshape(model.k,6+3*model.rank)
        bias[:,:3] = torch.as_tensor(centers,device=bias.device)
        log_std = torch.as_tensor(.5*np.log(variance),device=bias.device)
        bias[:,3:6] = 3*torch.atanh((log_std/3).clamp(-.98,.98))
        model.logits.bias.copy_(torch.as_tensor(np.log(probability),device=bias.device))
    return dict(color_centers=centers.tolist(),channel_variances=variance.tolist(),weights=probability.tolist(),samples=len(x))


def sample(parameters, generator, count=1):
    """All operations on the model device; one global component per RGB state."""
    weights, means, variance, factors = parameters
    labels = torch.multinomial(weights.exp(),count,replacement=True,generator=generator)
    b = torch.arange(len(means),device=means.device)[:,None]
    mu, v, u = means[b,labels], variance[b,labels], factors[b,labels]
    diagonal = torch.randn(mu.shape,device=mu.device,generator=generator)
    low = torch.randn((*mu.shape[:2],u.shape[-1]),device=mu.device,generator=generator)
    return mu+v.sqrt()*diagonal+torch.einsum('bmdr,bmr->bmd',u,low), labels


def normalization(st, ss):
    """Gaussian-reference baseline only; neither a teacher call nor an exact model."""
    ratio2 = (ss/st)**2
    return ratio2, max(float(ss*np.sqrt(max(0.,1-ratio2))),.01)


def physical_moments(parameters):
    weights, means, variance, factors = parameters
    p = weights.exp()
    mean = (p[:,:,None]*means).sum(1)
    within = variance+factors.square().sum(-1)
    total = (p[:,:,None]*(within+(means-mean[:,None]).square())).sum(1)
    return mean, total
