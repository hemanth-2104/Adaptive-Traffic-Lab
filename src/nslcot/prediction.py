"""Cached-feature classifiers and the validation-selected three-seed ensemble."""
from functools import lru_cache
import numpy as np
import torch
from .io import ROOT, load_json
from .experiments import load_classifier

DEC_ENSEMBLES = {
    'ensemble_gru_1': ('gru_1',),
    'ensemble_gru_5': ('gru_5',),
    'ensemble_gru_1_5': ('gru_1', 'gru_5'),
}

@lru_cache(maxsize=24)
def loaded(path):
    return load_classifier(path)

def standardized(feature, checkpoint):
    feature=np.asarray(feature,dtype=np.float32)
    mean=np.asarray(checkpoint['mean'],dtype=np.float32)
    std=np.asarray(checkpoint['std'],dtype=np.float32)
    if feature.shape!=mean.shape or not np.isfinite(feature).all() or np.any(std<=0):
        raise ValueError('Invalid feature vector or checkpoint normalization')
    return torch.from_numpy((feature-mean)/std).unsqueeze(0)

def ensemble_probabilities(feature, root=None, *, families=None):
    root=root or ROOT
    selection=load_json(root/'results/training/selection.json')
    if families is None:
        chosen=load_json(root/'results/ensemble/selection.json')['selected']
        families=('feedforward','latent_gru') if chosen=='combined' else (chosen,)
    if not families or any(name not in ('feedforward','latent_gru','gru_1','gru_5') for name in families):
        raise ValueError('Unsupported ensemble family')
    family_probabilities=[]
    with torch.inference_mode():
        for name in families:
            members=[]
            for fit in selection['selected'][name]['fits']:
                model,ckpt=loaded(str(root/fit['checkpoint']))
                members.append(model(standardized(feature,ckpt)).softmax(-1)[0])
            if len(members)!=3:raise ValueError('Expected the three recorded training seeds')
            family_probabilities.append(torch.stack(members).mean(0))
    return torch.stack(family_probabilities).mean(0).tolist()
