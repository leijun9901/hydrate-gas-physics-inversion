"""Random tensors exercise interfaces; no trained weights or study data are used."""
import torch
import numpy as np
from model import DualStreamJointResUNet, losses
from physical_losses import rp_loss, sign_loss
from pcft_objective import pcft_objective, weights_for_epoch
from metrics import counts_for, finalize
torch.manual_seed(0)
net=DualStreamJointResUNet().eval()
seismic=torch.randn(1,1,32,32); prior=torch.randn(1,2,32,32)
elastic,sat=net(seismic,prior)
shape=(1,32,32); full=lambda v:torch.full(shape,v)
batch={'mask':torch.ones(shape,dtype=torch.bool),'elastic':torch.zeros(1,2,32,32),'sh':full(0.),'sg':full(0.),'vp0':full(1800.),'ai0':full(3.0e6),'rho0':full(1700.),'vs0':full(500.),'phi':full(.5),'kdry':full(1.e9)}
sup,_=losses(elastic,sat,batch,torch.ones(2));rp,_=rp_loss(elastic,sat,batch);sign=sign_loss(elastic,sat,batch)
assert all(torch.isfinite(x) for x in (sup,rp,sign))
total, components = pcft_objective(elastic, sat, batch, torch.ones(2), epoch=3)
assert torch.isfinite(total) and components["rp_weight"] == weights_for_epoch(3)[0]
ref={'vp':np.full((32,32),1800.),'ai':np.full((32,32),3.),'sh':np.zeros((32,32)),'sg':np.zeros((32,32))}
result=finalize(counts_for(ref,ref,{'vp':ref['vp'],'ai':ref['ai']}))
print('Output shapes:',tuple(elastic.shape),tuple(sat.shape))
print('Finite losses:',True,'; identity Vp MAE:',result['vp_global_mae'])
print('Epoch 3 PCFT weights:', weights_for_epoch(3))
print('Illustrative random inputs only; these are not manuscript results.')
