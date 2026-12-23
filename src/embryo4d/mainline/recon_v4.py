"""Area validation, proper-axis alignment and frozen tensor diagnostic definitions."""

from collections import defaultdict
from itertools import product

import numpy as np
from scipy import ndimage

from embryo4d.mainline import recon_ceiling as rc, recon_e5 as e5, recon_v2 as v2

ARMS = {
    "A2c": ("S","M",.5), "SM1": ("S","M",1.), "SO05": ("S","O",.5), "SO1": ("S","O",1.),
    "FM05": ("F","M",.5), "FM1": ("F","M",1.), "FO05": ("F","O",.5), "FO1": ("F","O",1.),
}
GENERATABLE = ("SM1","FM05","FM1")
PRIORITY = ("A2c","SM1","FM1","FO1")
MODES = ("orthogonal","normal")
RIGHT_SIGNS = tuple(s for s in product((1,-1),repeat=3) if np.prod(s)==1)
MIRROR_SIGNS = tuple(s for s in product((1,-1),repeat=3) if np.prod(s)==-1)
VAR_FLOOR = rc.GRID**2/12
SEED = 20261221


def log_shape(cov):
    values,axes=np.linalg.eigh(cov)
    log=np.log(np.maximum(values,VAR_FLOOR))
    log-=log.mean(axis=-1,keepdims=True)
    return (axes*log[...,None,:]) @ axes.swapaxes(-1,-2)


def metric(log, strength):
    values,axes=np.linalg.eigh(log)
    return (axes*np.exp(-strength*values)[...,None,:]) @ axes.swapaxes(-1,-2)


def rotate_metric(axes, log, strength):
    return axes @ metric(log,strength) @ axes.T


def shell_metric(axes, ratios, strength):
    """Equivalent diagonal log metric evaluated through the frozen A2c path."""
    return v2.a2_metrics(axes,ratios,strength)


def right_axes(axes, previous=None):
    fixed=np.array(axes,copy=True)
    if np.linalg.det(fixed)<0:
        fixed[:,-1]*=-1
    if previous is not None:
        signs=max(RIGHT_SIGNS,key=lambda group:np.dot(np.diag(previous.T@fixed),group))
        fixed*=signs
    return fixed


def average(mappings):
    sums,counts={},defaultdict(int)
    for mapping in mappings:
        for key,value in mapping.items():
            if key not in sums:
                sums[key]=np.zeros_like(value,dtype=float)
            sums[key]+=value
            counts[key]+=1
    return {key:value/counts[key] for key,value in sums.items()},dict(counts)


def sign_scores(points, reference, choices=RIGHT_SIGNS):
    shared=sorted(points.keys()&reference.keys())
    if not shared:
        raise ValueError("no shared named-stage coordinates for sign alignment")
    x=np.asarray([points[key] for key in shared])
    y=np.asarray([reference[key] for key in shared])
    return np.mean(np.sum((x[None]*np.asarray(choices)[:,None,:]-y)**2,axis=2),axis=1)


def loo_tensor(target,skeletons,tensors):
    """Fit sign reference and tensor means using training embryos only."""
    train=sorted(set(skeletons)-{target})
    reference=skeletons[train[0]]
    previous=None
    for iteration in range(1,101):
        chosen={e:RIGHT_SIGNS[int(sign_scores(skeletons[e],reference).argmin())] for e in train}
        if chosen==previous:
            break
        previous=chosen
        reference,_=average({k:x*np.asarray(chosen[e]) for k,x in skeletons[e].items()} for e in train)
    else:
        raise ValueError("training sign reference did not converge")
    scores=sign_scores(skeletons[target],reference)
    sign=RIGHT_SIGNS[int(scores.argmin())]
    aligned=[]
    for embryo in train:
        s=np.asarray(chosen[embryo])
        aligned.append({key:mat*s[:,None]*s[None,:] for key,mat in tensors[embryo].items()})
    mean,counts=average(aligned)
    return chosen,sign,mean,counts,dict(reference=reference,residuals=scores,iterations=iteration,
                                      mirror=sign_scores(skeletons[target],reference,MIRROR_SIGNS))


def face_readouts(labels, names, shell):
    """Use E5 face weights on both total and near-shell subsets of each edge."""
    a,b=rc.interface_faces(labels)
    data=labels.ravel()
    n=len(names)+1
    ca,cb=data[a],data[b]
    pair=np.minimum(ca,cb).astype(int)*n+np.maximum(ca,cb)
    counts=np.bincount(pair,minlength=n*n)
    native=counts*rc.GRID**2
    threshold=native>=rc.THRESHOLD
    keep=threshold[pair]
    a,b,ca,cb,pair=(p[keep] for p in (a,b,ca,cb,pair))
    near=ndimage.binary_dilation(~shell,rc.ball(2),border_value=1).ravel()
    at_wall=near[a]|near[b]
    grad=np.zeros((len(a),3),dtype=float)
    coords_a=np.asarray(np.unravel_index(a,labels.shape)).T
    coords_b=np.asarray(np.unravel_index(b,labels.shape)).T
    for cell,box in enumerate(ndimage.find_objects(labels,max_label=len(names)),1):
        faces=np.flatnonzero((ca==cell)|(cb==cell))
        if not len(faces):
            continue
        halo=e5.GAUSS_RADIUS+2
        origin=np.array([sl.start for sl in box])-halo
        field=ndimage.gaussian_filter(np.pad(labels[box]==cell,halo).astype(np.float32),
                 e5.GAUSS_SIGMA,radius=e5.GAUSS_RADIUS,mode="constant")
        x,y=coords_a[faces]-origin,coords_b[faces]-origin
        sign=np.where(ca[faces]==cell,1.,-1.)
        for axis,step in enumerate(np.eye(3,dtype=int)):
            dx=field[tuple((x+step).T)]-field[tuple((x-step).T)]
            dy=field[tuple((y+step).T)]-field[tuple((y-step).T)]
            grad[faces,axis]+=sign*(dx+dy)/4
    length=np.linalg.norm(grad,axis=1)
    nonzero=length>e5.EPSILON
    weights=np.divide(length,np.abs(grad).sum(axis=1),out=np.ones_like(length),where=nonzero)
    corrected=np.bincount(pair,weights=weights*rc.GRID**2,minlength=n*n)
    ids=np.flatnonzero(threshold)
    pair_names=[(names[i//n],names[i%n]) for i in ids]
    size=rc.GRID**2
    frac_native=float(at_wall.mean()) if len(a) else 0.
    frac_normal=float(np.sum(weights[at_wall])/weights.sum()) if len(a) else 0.
    return dict(orthogonal=(dict(zip(pair_names,native[ids],strict=True)),frac_native),
                normal=(dict(zip(pair_names,corrected[ids],strict=True)),frac_normal),
                faces=len(a),zero=int((~nonzero).sum()),native_total=len(a)*size)


def calibration_pass(metrics):
    return (all(metrics[key][0]<=.03 and metrics[key][1]<=.06 for key in ("plane","sphere"))
            and metrics["large_small"][0]<=.10)


def ordered_decision(valid,contact_gain,shape_gain,gates,retained):
    if not valid:
        return 0,None
    if min(contact_gain,shape_gain)<.2-1e-12:
        return 1,None
    for decision,acceptable in ((2,gates),(3,retained)):
        for name in GENERATABLE:
            if acceptable.get(name,False):
                return decision,name
    return 4,None


def network(a,b,nodes):
    result=rc.network_metrics(a,b,nodes)
    combined=a.keys()|b.keys()
    total_a,total_b=sum(a.values()),sum(b.values())
    miss=sum(a[k] for k in a.keys()-b.keys())
    false=sum(b[k] for k in b.keys()-a.keys())
    return dict(weighted_jaccard=result["jaccard"],neighbor_tv=result["neighbor_tv"],
                binary_jaccard=len(a.keys()^b.keys())/len(combined) if combined else None,
                truth_total=total_a,pred_total=total_b,miss_area=miss,false_area=false,
                miss_ratio=miss/total_a if total_a else None,false_ratio=false/total_b if total_b else None)


def collapse(areas,mapping):
    merged=defaultdict(float)
    for (a,b),area in areas.items():
        if mapping[a]!=mapping[b]:
            merged[tuple(sorted((mapping[a],mapping[b])))]+=area
    return dict(merged)


def near_axes(values):
    sorted_values=np.sort(np.sqrt(np.maximum(values,VAR_FLOOR)))
    return bool(np.any(np.diff(sorted_values)/sorted_values[1:]<=.05))


def factorial(values):
    """Differences of level means and two-factor differences of differences."""
    coded=np.array([[1 if d=="F" else -1,1 if s=="O" else -1,1 if k==1 else -1]
                    for d,s,k in ARMS.values()])
    vals=np.asarray([values[m] for m in ARMS])
    terms={"direction":(0,),"source":(1,),"strength":(2,),
           "direction:source":(0,1),"direction:strength":(0,2),"source:strength":(1,2)}
    return {key:float(np.dot(vals,np.prod(coded[:,axes],axis=1))*2**len(axes)/len(vals))
            for key,axes in terms.items()}
