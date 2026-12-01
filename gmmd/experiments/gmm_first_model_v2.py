"""Versioned conditional-mean skip, retaining the frozen first optimization trial."""
import torch
from torch import nn

from gmmd.experiments.gmm_first_model import (
    Student as OriginalStudent, nll, initialize_from_samples, sample,
    normalization, physical_moments)


class Student(OriginalStudent):
    def __init__(self,k,width=32,rank=4):
        super().__init__(k,width,rank)
        # This path keeps raw RGB/time information outside GroupNorm blocks.
        # It changes means only; full covariance/density and gradients are unchanged.
        self.condition_skip=nn.Conv2d(7,k*3,1)
        nn.init.zeros_(self.condition_skip.weight)
        nn.init.zeros_(self.condition_skip.bias)

    def forward(self,state,times):
        weights,means,variance,factors=super().forward(state,times)
        fixed=torch.cat([state,times[:,:,None,None].expand(-1,-1,*state.shape[-2:])],1)
        addition=self.condition_skip(fixed).reshape(len(state),self.k,-1)
        return weights,means+addition,variance,factors
