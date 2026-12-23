"""Readout, geometry and frozen branch decisions for the E5 diagnosis."""

from itertools import product

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError

from embryo4d.mainline import recon_ceiling as rc

BASELINE = "A2c"
ARMS = ("C", "V", "CV", "F", "O_full")
METHODS = (BASELINE, *ARMS)
DISTANCES = (.25, .50, .75)
FOCUS = ("ABp","EMS","ABa","ABpl","ABpr","P2","ABal","ABar")
BRANCH_EDGES = (("ABp","EMS"),("ABpl","ABpr"),("ABa","ABp"))
GAUSS_SIGMA = 2
GAUSS_RADIUS = 6
EPSILON = 1e-12


def normal_areas(labels, names, eligible):
    """Read corrected positive faces while retaining the native threshold mask."""
    a,b = rc.interface_faces(labels)
    flat = labels.ravel()
    ca,cb = flat[a],flat[b]
    n = len(names)+1
    allowed = np.zeros(n*n,dtype=bool)
    codes = {name:code for code,name in names.items()}
    for left,right in eligible:
        x,y = sorted((codes[left],codes[right]))
        allowed[x*n+y] = True
    pair = np.minimum(ca,cb).astype(int)*n+np.maximum(ca,cb)
    keep = allowed[pair]
    a,b,ca,cb,pair = (array[keep] for array in (a,b,ca,cb,pair))
    grad = np.zeros((len(a),3),dtype=np.float64)
    if len(a):
        points_a = np.array(np.unravel_index(a,labels.shape)).T
        points_b = np.array(np.unravel_index(b,labels.shape)).T
        for code,box in enumerate(ndimage.find_objects(labels,max_label=len(names)),1):
            faces = np.flatnonzero((ca==code)|(cb==code))
            if not len(faces):
                continue
            halo = GAUSS_RADIUS+2
            origin = np.array([sl.start for sl in box])-halo
            indicator = np.pad(labels[box]==code,halo).astype(np.float32)
            smooth = ndimage.gaussian_filter(indicator,GAUSS_SIGMA,
                                             radius=GAUSS_RADIUS,mode="constant")
            local_a,local_b = points_a[faces]-origin,points_b[faces]-origin
            sign = np.where(ca[faces]==code,1.,-1.)
            for axis in range(3):
                step = np.eye(3,dtype=int)[axis]
                fa = smooth[tuple((local_a+step).T)]-smooth[tuple((local_a-step).T)]
                fb = smooth[tuple((local_b+step).T)]-smooth[tuple((local_b-step).T)]
                grad[faces,axis] += sign*(fa+fb)/4
    norm = np.linalg.norm(grad,axis=1)
    l1 = np.abs(grad).sum(axis=1)
    nonzero = norm>EPSILON
    weights = np.divide(norm,l1,out=np.ones_like(norm),where=nonzero)
    result = np.bincount(pair,weights=weights*rc.GRID**2,minlength=n*n)
    areas = {(names[i//n],names[i%n]):float(result[i]) for i in np.flatnonzero(result)}
    zeros = np.bincount(pair[~nonzero],minlength=n*n)
    counts = np.bincount(pair,minlength=n*n)
    detail = {(names[i//n],names[i%n]):(int(counts[i]),int(zeros[i])) for i in np.flatnonzero(counts)}
    return areas,dict(selected_faces=len(norm),zero_faces=int((~nonzero).sum()),edge_faces=detail)


def full_metric(covariance):
    """Volume-normalized inverse spatial covariance for full-strength O_full."""
    values,axes=np.linalg.eigh(covariance)
    floor=rc.GRID**2/12
    logs=np.log(np.maximum(values,floor))
    return (axes*np.exp(logs.mean()-logs))@axes.T


def convexity(mask):
    """Volume of voxels divided by the convex hull of their closed cubes."""
    boundary=mask & ~ndimage.binary_erosion(mask)
    centers=np.argwhere(boundary)
    if not len(centers):
        raise ValueError("convexity needs a nonempty label")
    if len(centers)>=4:
        try:
            centers=centers[ConvexHull(centers).vertices]
        except QhullError:
            # Planar and linear center sets still span volume once expanded.
            pass
    corners=np.asarray(list(product((-.5,.5),repeat=3)))
    vertices=np.unique((centers[:,None,:]+corners).reshape(-1,3),axis=0)
    hull=ConvexHull(vertices)
    return np.count_nonzero(mask)/hull.volume


def boundary_position(mask, center):
    """Closed voxel-face distance in lattice units and nearest-voxel membership."""
    point=np.asarray(center,dtype=float)
    nearest=np.floor(point+.5).astype(int)
    valid=np.all((nearest>=0)&(nearest<mask.shape))
    inside=bool(valid and mask[tuple(nearest)])
    padded=np.pad(mask,1)
    core=tuple(slice(1,-1) for _ in range(3))
    nearest_squared=np.inf
    for axis,sign in product(range(3),(-1,1)):
        other=list(core)
        other[axis]=slice(0,-2) if sign<0 else slice(2,None)
        exposed=np.argwhere(mask & ~padded[tuple(other)])
        if not len(exposed):
            continue
        delta=np.abs(exposed-point)
        distance=np.maximum(delta-.5,0.)
        distance[:,axis]=np.abs(exposed[:,axis]+sign*.5-point[axis])
        nearest_squared=min(nearest_squared,np.sum(distance**2,axis=1).min())
    distance=float(np.sqrt(nearest_squared))
    return inside,distance<=1.+EPSILON,distance


def feedback(target, observed):
    """One additive site update, with zero correction at missing cells."""
    observed=np.asarray(observed)
    return target+np.where(np.isfinite(observed).all(axis=1)[:,None],target-observed,0.)


def halved(b,t,base_b,base_t):
    return bool(np.isfinite([b,t,base_b,base_t]).all() and b<=.5*base_b+EPSILON and t<=base_t+EPSILON)


def pick_branch(valid, predicates):
    if not valid:
        return "不可判"
    return next((str(index) for index,passed in enumerate(predicates,1) if passed),"5")
