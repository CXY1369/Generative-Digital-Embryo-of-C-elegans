"""Frozen v5 quadratic costs, shape priors and level-two decision."""

from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import ndimage, optimize, sparse

from embryo4d.mainline import recon_ceiling as rc

ARMS = ("F", "D", "S", "T", "ST")
LOW, HIGH = .3, 2.5
FACE_MIN = 30
PENALTY = .01
SCALE_DONORS = 3
AGE_DONORS = 8
LOG = ("l00", "l01", "l02", "l11", "l12", "l22")


def scale_metric(metric, scales):
    """Choose the mean-one representative before the numerical volume solve."""
    scales = np.asarray(scales, dtype=float)
    return metric * (scales / scales.mean())[:, None, None]


def polynomial(x):
    a, b, c = x.T
    return np.column_stack((a*a, b*b, c*c, a*b, a*c, b*c, a, b, c, np.ones(len(x))))


def pair_moments(labels):
    """Store mean outer products of the degree-two monomials of each face."""
    a, b = rc.interface_faces(labels)
    ca, cb = labels.ravel()[a], labels.ravel()[b]
    n = int(labels.max()) + 1
    pair = np.minimum(ca, cb).astype(int)*n + np.maximum(ca, cb)
    counts = np.bincount(pair, minlength=n*n)
    valid = counts[pair] >= FACE_MIN
    if not valid.any():
        return {}
    ids = pair[valid]
    mid = (np.asarray(np.unravel_index(a[valid], labels.shape)).T +
           np.asarray(np.unravel_index(b[valid], labels.shape)).T) * (rc.GRID/2)
    x = polynomial(mid)
    groups = np.argsort(ids, kind="stable")
    ids, x = ids[groups], x[groups]
    keys, start = np.unique(ids, return_index=True)
    return {divmod(int(key), n):(p.T @ p / len(p),len(p))
            for key,p in zip(keys,np.split(x,start[1:]),strict=True)}


def face_system(moments, sites, metric, radius2):
    """Gram matrix of scale and intercept coefficients, with equal pair weight."""
    n = len(sites)
    linear = -2*np.einsum("nij,nj->ni", metric, sites)
    const = np.einsum("ni,nij,nj->n", sites, metric, sites)
    q = np.column_stack((metric[:,0,0],metric[:,1,1],metric[:,2,2],
                         2*metric[:,0,1],2*metric[:,0,2],2*metric[:,1,2],linear,const))/radius2
    one = np.eye(10)[-1]
    h = np.zeros((2*n, 2*n))
    for (a,b),(gram,_) in moments.items():
        i,j = a-1,b-1
        rows = np.array([q[i],-q[j],-one,one])
        where = np.ix_([i,j,n+i,n+j],[i,j,n+i,n+j])
        h[where] += rows @ gram @ rows.T
    return h / max(len(moments), 1)


def fit_scale(moments, sites, metric, radius2):
    """Fit component scales with a bound and mean constraint, profiling out b."""
    n = len(sites)
    scales, intercepts = np.ones(n), np.zeros(n)
    if not moments:
        return scales,intercepts
    h = face_system(moments, sites, metric, radius2)
    links = np.asarray(list(moments),dtype=int)-1
    graph = sparse.coo_matrix((np.ones(len(links)),links.T),shape=(n,n)).tocsr()
    _, labels = sparse.csgraph.connected_components(graph,directed=False)
    ridge = PENALTY/n
    for component in np.unique(labels):
        cells = np.flatnonzero(labels==component)
        if len(cells)==1:
            continue
        linear = -np.linalg.pinv(h[np.ix_(n+cells,n+cells)], hermitian=True) @ h[np.ix_(n+cells,cells)]
        reduced = h[np.ix_(cells,cells)] + h[np.ix_(cells,n+cells)] @ linear
        reduced = (reduced + reduced.T)/2
        # The equality-constrained linear solution avoids iterations away from bounds.
        ridge_system = reduced + ridge*np.eye(len(cells))
        unconstrained = np.linalg.solve(ridge_system,np.ones(len(cells)))
        unconstrained /= unconstrained.mean()
        if np.all((unconstrained>=LOW)&(unconstrained<=HIGH)):
            fit = unconstrained
        else:
            result = optimize.minimize(
                lambda s:(s @ reduced @ s + ridge*np.sum((s-1)**2), 2*(reduced@s + ridge*(s-1))),
                np.clip(unconstrained,LOW,HIGH),jac=True,method="SLSQP",
                bounds=optimize.Bounds(LOW,HIGH),
                constraints=optimize.LinearConstraint(np.ones((1,len(cells))),len(cells),len(cells)),
                options={"ftol":1e-12,"maxiter":160})
            if not result.success or abs(result.x.mean()-1)>1e-10:
                raise ValueError(f"constrained scale fit failed: {result.message}")
            fit = result.x
        scales[cells] = fit
        intercepts[cells] = linear @ fit
    return scales,intercepts


def apply_scales(log, supported):
    scales = np.ones(len(log))
    if not np.any(supported):
        return scales
    values = np.exp(np.asarray(log)[supported])
    # Renormalize only supported cells so unsupported cells stay at unity.
    for _ in range(1024):
        values = np.clip(values,LOW,HIGH)
        values /= values.mean()
        if values.min()>=LOW-1e-13 and values.max()<=HIGH+1e-13:
            scales[supported] = np.clip(values,LOW,HIGH)
            return scales
    raise ValueError("scale normalization did not converge")


def fit_cell_scales(rows, exclude=None, *, leave_one=False):
    """Profile out a frame intercept, then fit the per-name stage coefficients."""
    source = rows[rows.embryo.ne(exclude)]
    fits, omissions = [],[]
    for band, band_rows in source.groupby("band",sort=True):
        names = sorted(band_rows.cell.unique())
        n = len(names)
        index = {name:i for i,name in enumerate(names)}
        by_embryo = {}
        for embryo, embryo_rows in band_rows.groupby("embryo",sort=True):
            a,b = np.zeros((n,n)),np.zeros(n)
            supported = np.zeros(n,dtype=int)
            for _, frame in embryo_rows.groupby("frame",sort=False):
                i = np.array([index[name] for name in frame.cell])
                log_scale = np.log(frame.s.to_numpy())
                a[np.ix_(i,i)] += np.eye(len(i)) - 1/len(i)
                b[i] += log_scale-log_scale.mean()
                supported[i] = 1
            by_embryo[embryo] = a/len(embryo_rows),b/len(embryo_rows),supported
        gram, response, support = (np.sum(part,axis=0) for part in zip(*by_embryo.values(),strict=True))

        def rows_for(a,b,counts):
            coefficients = np.linalg.pinv(a,hermitian=True,rcond=1e-11) @ b
            return [dict(band=band,cell=cell,log_s=coef,s_donors=int(count))
                    for cell,coef,count in zip(names,coefficients,counts,strict=True)]

        fits.extend(rows_for(gram,response,support))
        if leave_one:
            for embryo,(a,b,counts) in by_embryo.items():
                omissions.extend(row | {"donor_excluded":embryo}
                                 for row in rows_for(gram-a,response-b,support-counts))
    result = pd.DataFrame(fits)
    return (result,pd.DataFrame(omissions)) if leave_one else result


def seen_ages(observations, dt):
    """Age from the first past observation, missing for a left-censored birth."""
    first = {}
    values = {}
    start = min(observations)
    for frame,names in sorted(observations.items()):
        for name in names:
            t = first.setdefault(name,frame)
            values[frame,name] = (frame-t)*dt if t>start else np.nan
    return values


def fit_age(rows, exclude=None):
    history = rows[rows.embryo.ne(exclude)].dropna(subset=["age",*LOG])
    output = []
    for name,by_name in history.groupby("cell",sort=True):
        numerator,denominator,count = np.zeros(6),0.,0
        for _, embryo_rows in by_name.groupby("embryo",sort=True):
            columns = ["age",*LOG]
            x = embryo_rows[columns]-embryo_rows.groupby("band")[columns].transform("mean")
            age, log = x.age.to_numpy(),x[list(LOG)].to_numpy()
            var = age @ age / len(age)
            if var>0:
                numerator += age @ log / len(age)
                denominator += var
                count += 1
        slope = numerator/denominator if count>=AGE_DONORS else np.zeros(6)
        for band,by_band in by_name.groupby("band",sort=True):
            output.append(dict(band=band,cell=name,age_mean=by_band.groupby("embryo").age.mean().mean(),
                               age_min=by_band.age.min(),age_max=by_band.age.max(),
                               age_donors=by_band.embryo.nunique(),slope_donors=count) |
                          dict(zip(LOG,slope,strict=True)))
    return pd.DataFrame(output, columns=["band","cell","age_mean","age_min","age_max",
                                         "age_donors","slope_donors",*LOG])


def age_adjustment(log, slope, age, center, low, high):
    return log if not np.isfinite(age) else log+slope*(np.clip(age,low,high)-center)


def decision(valid, rho, eligible, gates):
    """Apply the registered ordering separately to each area readout."""
    if not valid:
        return 0,None,False
    for arm in ("T","S","ST"):
        if eligible.get(arm,False) and gates[arm]:
            return 1,arm,True
    comparable = {"contact","temporal"}
    improves = lambda arm: (
        eligible.get(arm,False) and rho["F"]["shape"]-rho[arm]["shape"]>=.5-1e-12 and
        all(rho[arm][family]<=rho["F"][family]+.02+1e-12 for family in comparable))
    s, st = improves("S"),improves("ST")
    if s or st:
        return 2,("ST" if st and (not s or rho["ST"]["temporal"]<=1 and rho["S"]["temporal"]>1) else "S"),False
    if (eligible.get("T",False) and rho["T"]["temporal"]<=1+1e-12 and
            all(rho["T"][k]<=rho["F"][k]+.02+1e-12 for k in ("contact","shape"))):
        return 3,"T",False
    return 4,"F",False

CURVATURE_SIGMA = 2
CURVATURE_RADIUS = 6


def sphere_fixture(radius_um, shift):
    """Put a sphere inside a second label with a margin for Gaussian smoothing."""
    half_width = np.ceil((radius_um + np.abs(shift)) / rc.GRID).astype(int) + CURVATURE_RADIUS + 2
    axes = np.ogrid[tuple(slice(-width, width + 1) for width in half_width)]
    distance_sq = sum((axis * rc.GRID - center)**2 for axis, center in zip(axes, shift, strict=True))
    return np.where(distance_sq <= radius_um**2, 1, 2).astype(np.uint8), 1. / radius_um


def _mechanism_faces(labels, shell, core, named):
    """Count exposed faces and index each shared face between named cells."""
    shape = labels.shape
    ids = labels.ravel()
    wall_side = ~(shell.ravel() | core.ravel())
    core_side = core.ravel()
    size = len(named)
    boundary = np.zeros(size, dtype=np.int64)
    wall = np.zeros_like(boundary)
    core_faces = np.zeros_like(boundary)
    contact_a, contact_b = [], []
    for axis in range(3):
        low = [slice(None)] * 3
        high = low.copy()
        low[axis], high[axis] = slice(None, -1), slice(1, None)
        coords = np.nonzero(labels[tuple(low)] != labels[tuple(high)])
        a = np.ravel_multi_index(coords, shape)
        b = a + int(np.prod(shape[axis + 1:]))
        for own, other in ((a, b), (b, a)):
            code = ids[own]
            background = ids[other] == 0
            boundary += np.bincount(code, minlength=size)
            wall += np.bincount(code[background & wall_side[other]], minlength=size)
            core_faces += np.bincount(code[background & core_side[other]], minlength=size)
        shared = named[ids[a]] & named[ids[b]]
        contact_a.append(a[shared])
        contact_b.append(b[shared])
        # A voxel bordering the grid edge has an exterior face on that side.
        for side in (0, -1):
            exposed = np.bincount(labels.take(side, axis=axis).ravel(), minlength=size)
            boundary += exposed
            wall += exposed
    return boundary, wall, core_faces, np.concatenate(contact_a), np.concatenate(contact_b)


_CURVATURE_MIXED_AXES = ((0, 1), (0, 2), (1, 2))


def _contact_derivatives(labels, boxes, codes, a, b):
    """Evaluate derivatives of smoothed indicator differences at digital face midpoints."""
    ids = labels.ravel()
    ca, cb = ids[a], ids[b]
    points_a = np.asarray(np.unravel_index(a, labels.shape)).T
    points_b = np.asarray(np.unravel_index(b, labels.shape)).T
    grad = np.zeros((len(a), 3))
    diagonal = np.zeros_like(grad)
    mixed = np.zeros_like(grad)
    halo = CURVATURE_RADIUS + 2
    for code in codes:
        faces = np.flatnonzero((ca == code) | (cb == code))
        if not len(faces):
            continue
        box = boxes[code - 1]
        origin = np.array([bounds.start for bounds in box]) - halo
        indicator = np.pad(labels[box] == code, halo).astype(np.float32)
        smooth = ndimage.gaussian_filter(indicator, CURVATURE_SIGMA, radius=CURVATURE_RADIUS,
                                         mode="constant")
        ia = np.ravel_multi_index(tuple((points_a[faces] - origin).T), smooth.shape)
        ib = np.ravel_multi_index(tuple((points_b[faces] - origin).T), smooth.shape)
        steps = np.asarray(smooth.strides) // smooth.itemsize
        field = smooth.ravel()
        sign = np.where(ca[faces] == code, 1., -1.)

        def midpoint(step):
            return (field[ia + step] + field[ib + step]) * .5

        center = midpoint(0)
        for axis, step in enumerate(steps):
            positive, negative = midpoint(step), midpoint(-step)
            grad[faces, axis] += sign * (positive - negative) * .5
            diagonal[faces, axis] += sign * (positive + negative - 2 * center)
        for column, (axis_i, axis_j) in enumerate(_CURVATURE_MIXED_AXES):
            step_i, step_j = steps[axis_i], steps[axis_j]
            mixed[faces, column] += sign * (midpoint(step_i + step_j) - midpoint(step_i - step_j)
                                           - midpoint(-step_i + step_j) + midpoint(-step_i - step_j)) * .25
    return grad, diagonal, mixed


def mechanism(labels, names, shell, core):
    """Measure native boundary areas, six-connected topology and signed contact curvature.

    Exterior wall and core areas count exposed faces against outside-shell background
    and core background, respectively. Other gaps contribute only to total boundary
    area. Curvature weights shared faces by the normal area correction used in E5.
    """
    codes = sorted(code for code in names if code > 0)
    if not codes:
        return {}
    size = max(int(labels.max()), codes[-1]) + 1
    named = np.zeros(size, dtype=bool)
    named[codes] = True
    boundary, wall, core_faces, a, b = _mechanism_faces(labels, shell, core, named)
    boxes = ndimage.find_objects(labels, max_label=codes[-1])
    ca, cb = labels.ravel()[a], labels.ravel()[b]
    grad, diagonal, mixed = _contact_derivatives(labels, boxes, codes, a, b)
    norm = np.linalg.norm(grad, axis=1)
    valid = norm > 1e-12
    unit = grad[valid] / norm[valid, None]
    normal_second = (diagonal[valid] * unit**2).sum(axis=1)
    for column, (i, j) in enumerate(_CURVATURE_MIXED_AXES):
        normal_second += 2 * mixed[valid, column] * unit[:, i] * unit[:, j]
    # A positive indicator difference points inward, so the outward divergence
    # has the opposite sign. Half of that divergence is mean curvature.
    curvature = (normal_second - diagonal[valid].sum(axis=1)) / (2 * norm[valid] * rc.GRID)
    weights = norm[valid] / np.abs(grad[valid]).sum(axis=1)
    weight_sum = (np.bincount(ca[valid], weights=weights, minlength=size)
                  + np.bincount(cb[valid], weights=weights, minlength=size))
    curvature_sum = (np.bincount(ca[valid], weights=curvature * weights, minlength=size)
                     - np.bincount(cb[valid], weights=curvature * weights, minlength=size))
    valid_faces = np.bincount(ca[valid], minlength=size) + np.bincount(cb[valid], minlength=size)
    contact = np.bincount(ca, minlength=size) + np.bincount(cb, minlength=size)
    area = rc.GRID**2
    result = {}
    for code in codes:
        box = boxes[code - 1]
        if box is None:
            continue
        mask = labels[box] == code
        # Face-connected complement components that cannot reach the padded
        # exterior include empty space and other labels inside this cell.
        cavity_voxels = int(np.count_nonzero(ndimage.binary_fill_holes(mask) & ~mask))
        neighbor = None
        if boundary[code] > 0 and boundary[code] == contact[code]:
            others = np.unique(np.r_[cb[ca == code], ca[cb == code]])
            if len(others) == 1:
                neighbor = names[others[0]]
        result[names[code]] = dict(
            curvature=float(curvature_sum[code] / weight_sum[code]) if weight_sum[code] else np.nan,
            curvature_faces=int(valid_faces[code]),
            wall_fraction=float(wall[code] / boundary[code]),
            wall_area=float(wall[code] * area),
            enclosed=neighbor is not None,
            enclosing_neighbor=neighbor,
            cavity=bool(cavity_voxels),
            cavity_voxels=cavity_voxels,
            core_area=float(core_faces[code] * area),
            core_fraction=float(core_faces[code] / boundary[code]),
            boundary_area=float(boundary[code] * area),
            contact_area=float(contact[code] * area),
        )
    return result
