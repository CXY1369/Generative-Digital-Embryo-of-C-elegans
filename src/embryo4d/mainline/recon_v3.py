"""Sequential component repair and fixed-cohort systematic error diagnostics."""

from itertools import permutations, product

import numpy as np
from scipy import ndimage
from scipy.spatial.distance import pdist

from embryo4d.mainline import recon_v2 as v2

AXIS_ORDERS = tuple(permutations(range(3)))
FAMILIES = {"contact": 459, "shape": 108, "temporal": 24, "embryo": 3}
METHODS = ("A2c", "O")
CLOSE_AXIS = .05


def _neighbors(indices, shape):
    coords = np.array(np.unravel_index(indices, shape))
    for axis, direction in product(range(3), (-1, 1)):
        good = (coords[axis] + direction >= 0) & (coords[axis] + direction < shape[axis])
        points = coords[:, good].copy()
        points[axis] += direction
        yield np.ravel_multi_index(tuple(points), shape)


def _face_candidates(body, block, n):
    neighbor = np.concatenate(list(_neighbors(block.indices, body.shape)))
    votes = np.bincount(body.ravel()[neighbor], minlength=n+1)
    votes[0] = 0
    return neighbor, votes


def _block_key(block, names):
    return block.size, names[block.cell], int(block.indices.min())


def _block_id(block, names):
    return f"{names[block.cell]}@{int(block.indices.min())}"


def _small(block, totals):
    return block.size*1000 < totals[block.cell]


def _bridge_paths(body, block):
    """Enumerate shortest six-neighbor paths between a diagonally adjacent pair."""
    shape = body.shape
    flat = body.ravel()
    paths = set()
    for index in block.indices:
        start = np.asarray(np.unravel_index(index, shape))
        for offset in product((-1, 0, 1), repeat=3):
            steps = tuple(i for i, step in enumerate(offset) if step)
            end = start + offset
            if len(steps) < 2 or np.any(end < 0) or np.any(end >= shape):
                continue
            if flat[np.ravel_multi_index(tuple(end), shape)] != block.cell:
                continue
            for order in permutations(steps):
                cursor = start.copy()
                interior = []
                for axis in order[:-1]:
                    cursor[axis] += offset[axis]
                    interior.append(int(np.ravel_multi_index(tuple(cursor), shape)))
                paths.add(tuple(interior))
    return paths


def _bridge(labels, body, block, protected):
    flat = labels.ravel()
    active = body.ravel()
    paths = []
    for path in _bridge_paths(body, block):
        sites = np.array(path, dtype=np.intp)
        if np.any(flat[sites] == 0) or protected[sites].any():
            continue
        changes = sites[flat[sites] != block.cell]
        paths.append((len(changes), path))
    if not paths:
        return None
    boxes = ndimage.find_objects(body)
    for _, path in sorted(paths):
        sites = np.asarray(path)
        old = active[sites].copy()
        donors = set(old) - {0, block.cell}
        active[sites] = block.cell
        if all(ndimage.label(body[boxes[donor-1]] == donor, v2.SIX)[1] == 1 for donor in donors):
            active[block.indices] = block.cell
            moved = sites[flat[sites] != block.cell]
            flat[sites] = block.cell
            return moved, sites
        active[sites] = old
    return None


def clean_sequential(grid, target, names, *, trace=False):
    """Update connected recipient bodies after each accepted fragment transfer."""
    labels = np.array(grid, order="C", copy=True)
    target = np.asarray(target, dtype=int)
    n = len(target)
    _, original = v2.fragment_census(labels, n)
    totals = np.bincount(labels.ravel(), minlength=n+1)
    body = labels.copy()
    active, flat = body.ravel(), labels.ravel()
    protected = np.zeros(labels.size, dtype=bool)
    history, provenance = [], {}
    moved_fragment = large = bridged = bridge_voxels = 0
    pending = sorted(original,key=lambda b:_block_key(b,names))
    for block in pending:
        active[block.indices] = 0
        if not _small(block, totals):
            protected[block.indices] = True
            large += 1

    def record(block, phase, action, recipient, votes, neighbor, path=()):
        if not trace:
            return
        support = {provenance[i] for i in neighbor if i in provenance and active[i] == recipient}
        history.append(dict(sequence=len(history)+1, block=_block_id(block,names), source=names[block.cell],
                            size=len(block.indices), original_fraction=len(block.indices)/totals[block.cell],
                            phase=phase, action=action, recipient=names.get(recipient,""),
                            primary_faces=";".join(f"{names[c]}:{votes[c]}" for c in names if votes[c]),
                            support_blocks=";".join(sorted(support)),
                            bridge_path=";".join(map(str,path))))

    def try_merge(block,phase):
        nonlocal moved_fragment
        neighbor,votes = _face_candidates(body,block,n)
        code = block.cell
        if votes[code]:
            chosen,action = code,"joined_own_body"
        elif votes.max() > 0:
            chosen = min((i for i in names if votes[i]==votes.max()),key=names.__getitem__)
            action = "merged"
            moved_fragment += len(block.indices)
        else:
            record(block,phase,"deferred",0,votes,neighbor)
            return False
        record(block,phase,action,chosen,votes,neighbor)
        flat[block.indices] = active[block.indices] = chosen
        if trace:
            provenance.update({i:_block_id(block,names) for i in block.indices})
        return True

    for block in pending:
        if _small(block,totals):
            try_merge(block,"sequential")
        else:
            neighbor,votes = _face_candidates(body,block,n)
            record(block,"sequential","protected_large",0,votes,neighbor)

    # A successful bridge may consume a portion of another secondary block;
    # rebuild component membership before handling any stale block indices.
    while True:
        _, left = v2.fragment_census(labels,n)
        pending = [b for b in left if _small(b,totals) and not protected[b.indices].any()]
        pending.sort(key=lambda b:_block_key(b,names))
        progress = False
        for block in pending:
            if try_merge(block,"diagonal"):
                progress = True
                continue
            offered = _bridge(labels,body,block,protected)
            if offered is not None:
                moved,path = offered
                bridged += 1
                bridge_voxels += len(moved)
                neighbor,votes = _face_candidates(body,block,n)
                record(block,"diagonal","bridged",block.cell,votes,neighbor,path)
                if trace:
                    provenance.update({i:_block_id(block,names) for i in np.r_[block.indices,path]})
                progress = True
                break
        if not progress:
            break
    for block in pending:
        protected[block.indices] = True
        neighbor,votes = _face_candidates(body,block,n)
        record(block,"diagonal","no_legal_recipient",0,votes,neighbor)

    moves,lower,rounds = v2._balance(labels,target,protected)
    cells,_ = v2.fragment_census(labels,n)
    counts = np.array([row["voxels"] for row in cells])
    roster = (counts > 0).all()
    error = float(np.max(np.abs(counts-target)/target))
    info = dict(connected=bool(roster and not any(row["fragments"] for row in cells)),
                roster_ok=bool(roster), volume_ok=error<=.02, max_target_error=error,
                large_fragment_failed=bool(large), large_blocks=large, no_recipient_blocks=len(pending),
                moved_fragment_voxels=moved_fragment, bridge_blocks=bridged, bridge_voxels=bridge_voxels,
                balance_moves=moves,balance_lower_bound=lower,balance_rounds=rounds)
    return labels,info,history


def original_receivers(grid,names):
    """Record the v2 snapshot donors, including faces to transient fragments."""
    _,blocks = v2.fragment_census(grid,len(names))
    return {_block_id(b,names):names.get(v2._recipient(grid,b,len(names)),"")
            for b in blocks}


def axis_assignment(first, second):
    similarity = np.abs(first.T @ second)
    return max(AXIS_ORDERS,key=lambda p:sum(similarity[i,j] for i,j in enumerate(p)))


def near_axis(values):
    a,b,c = np.sort(values)
    return bool((b-a)/b <= CLOSE_AXIS or (c-b)/c <= CLOSE_AXIS)


def decompose(truth, pred):
    residual = np.asarray(pred)-np.asarray(truth)
    n,d = residual.shape
    if n<3 or d<1 or not np.isfinite(residual).all():
        raise ValueError("systematic decomposition requires complete paired embryo vectors")
    norms = np.sum(residual**2,axis=1)
    total = residual.sum(axis=0)

    def terms(count,total_sq,summed):
        t = total_sq/(count*d)
        b = (summed @ summed-total_sq)/(count*(count-1)*d)
        return t,b,b/t if t else np.nan

    t,b,ratio = terms(n,norms.sum(),total)
    jack = [terms(n-1,norms.sum()-norms[i],total-residual[i]) for i in range(n)]
    finite = [j[2] for j in jack if np.isfinite(j[2])]
    return (dict(embryos=n,dimensions=d,T=t,B=b,B_over_T=ratio,
                 loo_min=min(finite,default=np.nan),loo_max=max(finite,default=np.nan),
                 median_residual=float(np.median(np.sqrt(norms/d))),
                 median_truth_distance=float(np.median(pdist(truth))/np.sqrt(d))),jack)


def route(valid, controls, a2c_release, o_shape, contact_all, contact_early):
    if not valid or not controls:
        return "不可判"
    if a2c_release:
        return "保留 A2c"
    if o_shape and contact_all and contact_early:
        return "路 1"
    return "路 2"


def lineage_group(cell):
    for prefix in ("ABal","ABar","ABpl","ABpr","ABa","ABp","EMS","MS","P4","P3","P2","E","C","D"):
        if cell.startswith(prefix):
            return prefix
    return cell
