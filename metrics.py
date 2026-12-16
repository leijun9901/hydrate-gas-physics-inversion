"""Per-section count accumulation and pooled evaluation from the manuscript protocol.
Vp: m/s; AI: MRayl. Exclude padding before calling counts_for.
"""
import numpy as np
from skimage.metrics import structural_similarity
THR={'sh':.010,'sg':.004}

def divide(a,b):return float(a/b) if b else None

def counts_for(ref,pred,background):
    out={};mask={c:ref[c]>=t for c,t in THR.items()}
    mask['reservoir']=mask['sh']|mask['sg'];mask['global']=np.ones_like(mask['sh'])
    for region,area in mask.items():
        out[region+'_n']=int(area.sum())
        for field in ('vp','ai'):
            out[f'{field}_{region}_abs']=float(np.abs(pred[field]-ref[field])[area].sum(dtype=np.float64))
    for field,span in [('vp',750.),('ai',2.4)]:
        out[field+'_ssim_sum']=float(structural_similarity(ref[field],pred[field],data_range=span,win_size=7,gaussian_weights=False,use_sample_covariance=True,K1=.01,K2=.03,channel_axis=None))
    out['sections']=1
    dvp=pred['vp']-background['vp'];dai=pred['ai']-background['ai']
    for phase,thr in THR.items():
        truth=mask[phase];positive=pred[phase]>=thr
        for label,val in [('tp',positive&truth),('fp',positive&~truth),('fn',~positive&truth)]:out[phase+'_'+label]=int(val.sum())
        out[phase+'_pos_abs']=float(np.abs(pred[phase]-ref[phase])[truth].sum(dtype=np.float64))
        out[phase+'_pred_n']=int(positive.sum())
        violation=(dvp<0)|(dai<0) if phase=='sh' else (dvp>0)|(dai>0)
        out[phase+'_sign_bad']=int((positive&violation).sum())
        absent=not np.any(ref[phase])
        out[phase+'_absent_n']=int(positive.size) if absent else 0
        out[phase+'_absent_fp']=int(positive.sum()) if absent else 0
    return out

def finalize(out):
    result={}
    for region in ('global','reservoir','sh','sg'):
        for field in ('vp','ai'):result[f'{field}_{region}_mae']=divide(out[f'{field}_{region}_abs'],out[region+'_n'])
    for f in ('vp','ai'):result[f+'_ssim']=divide(out[f+'_ssim_sum'],out['sections'])
    for c in THR:
        tp,fp,fn=(out[c+'_'+k] for k in ('tp','fp','fn'))
        result[c+'_dice']=divide(2*tp,2*tp+fp+fn)
        result[c+'_mae_pos']=divide(out[c+'_pos_abs'],out[c+'_n'])
        result[c+'_svr_percent']=100*out[c+'_sign_bad']/out[c+'_pred_n'] if out[c+'_pred_n'] else None
        result[c+'_absent_fpr_percent']=100*out[c+'_absent_fp']/out[c+'_absent_n'] if out[c+'_absent_n'] else None
    return result
