"""Final level-one diagnostics, paired skeleton model, and shell perturbation."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from scipy.interpolate import PchipInterpolator
from scipy.special import expit, sph_harm_y

from . import level1 as r1
from . import level1b as b


STAGES = (8, 14, 24)
PRIMARY = ("near14", "near24", "sister_period", "branch_distance")
LIMIT = 12.
KAPPA = 4.
HARMONIC_DEGREE = 8


def check_training(names, count):
    assert len(names) == len(set(names)) == count, f"expected {count} distinct training embryos"


def volatility(numerator, denominator):
    return np.sqrt(np.mean(numerator) / np.mean(denominator))


def subspace(training):
    centered = training - training.mean(axis=0)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    return vt[singular > singular[0] * max(training.shape) * np.finfo(float).eps]


def projection_ratio(points, basis):
    total = np.sum(points**2, axis=-1)
    projected = np.sum((points @ basis.T)**2, axis=-1)
    return np.divide(projected, total, out=np.full_like(total, np.nan), where=total > 0)


def stage_index(data, stage):
    indices = np.flatnonzero(data.active.sum(axis=1) >= stage)
    return int(indices[0]) if len(indices) else None


def stage_points(data, stage):
    index = stage_index(data, stage)
    return data.position[index] if index is not None else np.full_like(data.position[0], np.nan)


def pair_distances(points, pairs):
    return np.linalg.norm(points[..., pairs[:, 0], :] - points[..., pairs[:, 1], :], axis=-1)


def near_pairs(training):
    in_all = np.flatnonzero(np.isfinite(training[..., 0]).all(axis=0))
    pairs = np.array(list(combinations(in_all, 2)), dtype=int).reshape(-1, 2)
    return pairs[pair_distances(training.mean(axis=0), pairs) < LIMIT]


def variances(values):
    n = np.isfinite(values).sum(axis=0)
    mean = np.divide(np.nansum(values, axis=0), n, out=np.zeros(n.shape), where=n > 0)
    total = np.nansum((values - mean)**2, axis=0)
    return n, np.divide(total, n - 1, out=np.full(n.shape, np.nan), where=n > 1)


def block_arrays(tree, skeletons, structure, dt):
    near, sisters, cross = structure
    values = {f"near{stage}": pair_distances(np.stack([stage_points(s, stage) for s in skeletons]), near[stage])
              for stage in STAGES}
    joints = [r1.joint(tree, s, dt, cross, sisters) for s in skeletons]
    for block in ("sister_period", "branch_distance"):
        values[block] = np.stack([j[block] for j in joints])
    return values


def grade(value):
    if .80 <= value <= 1.25:
        return "pass"
    if 1.25 < value <= 1.50:
        return "partial"
    return "fail"


AGES = b.AGES
WIDTH = len(AGES) * 3


def correlation(covariance):
    sd = np.sqrt(np.maximum(0., np.diagonal(covariance, axis1=-2, axis2=-1)))
    denominator = sd[..., None] * sd[..., None, :]
    shape = covariance.shape[-1]
    raw = np.divide(covariance, denominator, out=np.zeros_like(covariance), where=denominator > 0)
    eigen, axes = np.linalg.eigh(raw)
    repaired = (axes * np.maximum(eigen, 1e-3)[..., None, :]) @ axes.swapaxes(-2,-1)
    scale = np.sqrt(np.diagonal(repaired,axis1=-2,axis2=-1))
    return repaired / (scale[...,None]*scale[...,None,:]), sd


@dataclass(frozen=True)
class Clock:
    mean: np.ndarray
    sd: np.ndarray
    observed_sd: np.ndarray
    parents: tuple
    sisters: tuple
    parent_corr: float
    sister_corr: float

    def draw(self,rng,size):
        innovations=rng.normal(size=(size,len(self.sd)))
        s=self.sister_corr
        for a,b in self.sisters:
            innovations[:,b]=s*innovations[:,a]+np.sqrt(1-s*s)*innovations[:,b]
        clock=innovations.copy()
        c=self.parent_corr
        for i,p in enumerate(self.parents):
            if p>=0:
                clock[:,i]=c*clock[:,p]+np.sqrt(1-c*c)*innovations[:,i]
        return self.mean+clock*self.sd


def clock_model(values, parents, sisters, dt):
    covariance=np.cov(values,rowvar=False)
    v=values.var(axis=0,ddof=1)
    sd=np.where(v>0,np.sqrt(np.maximum(v-dt**2/12,(.1*dt)**2)),0.)
    family=[(i,p) for i,p in enumerate(parents) if p>=0]
    denom=sum(sd[i]*sd[p] for i,p in family)
    c=np.clip(sum(covariance[i,p] for i,p in family)/denom,0.,.98) if denom else 0.
    ia,ib=np.asarray(sisters,dtype=int).reshape(-1,2).T
    a,b=sd[ia],sd[ib]
    variance=np.maximum((values[:,ia]-values[:,ib]).var(axis=0,ddof=1)-dt**2/6,0.)
    numerator=np.sum(c*c*(a-b)**2+(1-c*c)*(a*a+b*b)-variance)
    denom=np.sum(2*(1-c*c)*a*b)
    s=np.clip(numerator/denom,0.,.99) if denom else 0.
    return Clock(values.mean(axis=0),sd,np.sqrt(v),parents,sisters,float(c),float(s))


@dataclass(frozen=True)
class Model:
    tree: r1.Lineage
    path_mean: np.ndarray
    path_sd: np.ndarray
    path_corr: np.ndarray
    bridge_corr: np.ndarray
    bridge_sd: np.ndarray
    g: np.ndarray
    conditional: np.ndarray
    fraction: np.ndarray
    clock: Clock
    other_mean: np.ndarray
    other_sd: np.ndarray
    balance: np.ndarray
    splits: np.ndarray
    tail: np.ndarray
    dt: float
    shape_times: np.ndarray
    radial: np.ndarray
    start: int

    @property
    def mean(self):
        return np.r_[self.path_mean.ravel(),self.clock.mean,self.other_mean]

    def paths(self,rng, split):
        total=len(split)
        path=np.empty((total,*self.path_mean.shape))
        rho=self.path_corr[1:,0]
        lower=np.linalg.cholesky(self.path_corr[1:,1:]-np.outer(rho,rho))

        def follow(cell,birth):
            path[:,cell,0]=birth
            sd=self.path_sd[cell]
            z=b.safe_divide(birth,sd[0])
            path[:,cell,1:]=(rho[:,None]*z[:,None]+lower@rng.normal(size=(total,len(AGES)-1,3)))*sd[1:]

        for root in self.tree.roots:
            follow(root,rng.normal(size=(total,3))*self.path_sd[root,0])
        for j,mo in enumerate(self.tree.events):
            a,bb=self.tree.children[mo]
            parent=b.safe_divide(path[:,mo,-1],self.path_sd[mo,-1])
            error=self.g[j]*parent[...,None]+np.einsum("aij,naj->nai",self.conditional[j],
                                                       rng.normal(size=(total,3,2)))
            mu_a,mu_b=self.path_mean[a,0],self.path_mean[bb,0]
            f=self.fraction[j]
            middle=f*mu_a+(1-f)*mu_b+error[...,0]
            sep=mu_a-mu_b+error[...,1]
            share=split[:,j,None]
            follow(a,middle+(1-share)*sep-mu_a)
            follow(bb,middle-share*sep-mu_b)
        return path

    def draw(self,rng,size=1):
        timing=self.clock.draw(rng,size)
        other=self.other_mean+rng.normal(size=(size,len(self.other_mean)))*self.other_sd
        offset=len(self.tree.roots)-1
        shares=expit(other[:,offset:offset+len(self.tree.events)])
        paths=self.paths(rng,shares)
        duration=rng.normal(*self.tail,size=size)
        return paths,np.c_[timing,other],duration

    def realize(self,path,marks,duration):
        return b.realize(self,np.r_[(self.path_mean+path).ravel(),marks],duration)


def fit(tree,names,truth,template,dt,expected):
    check_training(names,expected)
    times,radii,start=template
    path, other, clocks, fractions, root_curves, split_curves, tails=[],[],[],[],[],[],[]
    layout=r1.MarkLayout.for_tree(tree).slices
    for name in names:
        data=truth[name]
        geom=b.shell_marks(data)
        latent,_=b.transform_paths(data,r1.Shell(times,radii,geom),dt)
        path.append([b.sample_path(latent[data.visible(i),i]) for i in range(len(tree.names))])
        marks,_,split,root=r1.extract_marks(tree,data,dt)
        s=marks[layout["split_share"]]
        fractions.append(expit(s))
        other.append(np.r_[marks[layout["root_share"]],s,geom])
        clocks.append(data.events*dt)
        root_curves.append(root)
        split_curves.append(split)
        tails.append(data.tail*dt)
    path,other,frac=map(np.asarray,(path,other,fractions))
    mu=path.mean(axis=0)
    sd=path.std(axis=0,ddof=1)
    corr=b.correlation_matrix(path-mu,np.zeros((*mu.shape,2)),sd)
    bridges=[]
    for j,mo in enumerate(tree.events):
        a,bb=tree.children[mo]
        f=frac[:,j,None]
        xy=np.stack([path[:,mo,-1],f*path[:,a,0]+(1-f)*path[:,bb,0],path[:,a,0]-path[:,bb,0]],axis=-1)
        xy-=xy.mean(axis=0)
        bridges.append(np.einsum("nai,naj->aij",xy,xy)/(len(path)-1))
    cov=np.stack(bridges)
    rc,bridge_sd=correlation(cov)
    rho=rc[:,:,1:,0]
    conditional=rc[:,:,1:,1:]-rho[...,None]*rho[...,None,:]
    ch=np.linalg.cholesky(conditional)*bridge_sd[:,:,1:,None]
    p=tuple(tree.events.index(tree.parents[i]) if i in tree.parents else -1 for i in tree.events)
    sister=tuple((tree.events.index(a),tree.events.index(b)) for a,b in r1.sister_events(tree))
    return Model(tree,mu,sd,corr,rc,bridge_sd,rho*bridge_sd[:,:,1:],ch,frac.mean(axis=0),
                 clock_model(np.asarray(clocks),p,sister,dt),other.mean(axis=0),other.std(axis=0,ddof=1),
                 np.mean(root_curves,axis=0),np.mean(split_curves,axis=0),np.array([np.mean(tails),np.std(tails,ddof=1)]),
                 dt,times,radii,start)


def elastic_correlation(x,jacobian,sd,kappa=KAPPA):
    n=len(x)
    rows=[]
    physical=jacobian*sd[:,None,:]
    v=np.mean(np.sum(physical**2,axis=-1))
    for p,q in combinations(range(n),2):
        dx=x[p]-x[q]
        length=np.linalg.norm(dx)
        if 0<length<LIMIT:
            row=np.zeros((n,3))
            u=dx/length
            row[p]=u@physical[p]
            row[q]=-u@physical[q]
            rows.append(row.ravel())
    if not rows or v == 0 or kappa==0:
        return np.eye(3*n)
    edges=np.stack(rows)
    inv=np.linalg.inv(np.eye(3*n)+(kappa/v)*(edges.T@edges))
    inv=(inv+inv.T)/2
    sd=np.sqrt(np.diag(inv))
    return inv/(sd[:,None]*sd[None,:])


def symmetric_root(matrix):
    eigen, axes=np.linalg.eigh(matrix)
    return (axes*np.sqrt(eigen))@axes.T


def mixing_matrix(model,kappa=KAPPA):
    width=model.path_mean.size
    if kappa==0:
        return np.eye(width)
    average,shell,_=model.realize(np.zeros_like(model.path_mean),model.mean[width:],model.tail[0])
    born,end=model.tree.bounds(average.events,model.start,average.frames[-1]+1)
    interpolator=PchipInterpolator(AGES,np.eye(len(AGES)))
    cache={}
    matrix=np.zeros((width,width))
    for i in range(len(model.tree.names)):
        for j,age in enumerate(AGES):
            frame=int(np.rint(born[i]+age*max(1,end[i]-born[i]-1)))
            frame=int(np.clip(frame,average.frames[0],average.frames[-1]))
            if frame not in cache:
                row=frame-average.frames[0]
                active=np.flatnonzero(average.active[row])
                ages=np.clip((frame-born[active])/np.maximum(1,end[active]-born[active]-1),0.,1.)
                weights=interpolator(ages)
                points=np.einsum("nk,nka->na",weights,model.path_mean[active])
                sd=np.einsum("nk,nka->na",weights,model.path_sd[active])
                t=frame*model.dt
                h=.001
                jac=np.stack([(b.from_shell(points+h*u,shell,t)-b.from_shell(points-h*u,shell,t))/(2*h)
                              for u in np.eye(3)],axis=-1)
                mix=symmetric_root(elastic_correlation(average.position[row,active],jac,sd,kappa))
                cache[frame]=(active,weights,mix)
            out=slice(i*WIDTH+3*j,i*WIDTH+3*j+3)
            active,weights,mix=cache[frame]
            hit=np.flatnonzero(active==i)
            if not len(hit):
                matrix[out,out]=np.eye(3)
                continue
            offset=3*int(hit[0])
            for k,cell in enumerate(active):
                inp=slice(cell*WIDTH,(cell+1)*WIDTH)
                matrix[out,inp]=np.einsum("ij,k->ikj",mix[offset:offset+3,3*k:3*k+3],
                                          weights[k]).reshape(3,WIDTH)
    return matrix


def normalized(paths,sd):
    return np.divide(paths,sd,out=np.zeros_like(paths),where=sd>0)


def scale_mixer(model,matrix,fold,count=20_000):
    sd=model.path_sd.ravel()
    rng=r1.random_stream(fold,0,8)
    total=np.zeros(len(sd))
    square=np.zeros_like(total)
    for j in range(0,count,512):
        n=min(512,count-j)
        paths,_,_=model.draw(rng,size=n)
        changed=normalized(paths.reshape(n,-1),sd)@matrix.T
        total+=changed.sum(axis=0)
        square+=(changed**2).sum(axis=0)
    deviation=np.sqrt(np.maximum(0.,(square-total**2/count)/(count-1)))
    return b.safe_divide(sd,deviation)


def relink(model,mixed,raw):
    result=mixed.copy()
    for j,mo in enumerate(model.tree.events):
        a,b_=model.tree.children[mo]
        f=model.fraction[j]
        before=f*raw[...,a,0,:]+(1-f)*raw[...,b_,0,:]
        after=f*result[...,a,0,:]+(1-f)*result[...,b_,0,:]
        parent=normalized(result[...,mo,-1,:]-raw[...,mo,-1,:],model.path_sd[mo,-1])
        shift=before+model.g[j,:,0]*parent-after
        offset=model.path_corr[:,0,None]*shift[...,None,:]
        result[...,a,:,:]+=offset
        result[...,b_,:,:]+=offset
    return result


def mixed_paths(model,raw,matrix,scale):
    if scale is None:
        return raw.copy()
    z=normalized(raw.reshape(-1,model.path_mean.size),model.path_sd.ravel())
    transformed=(z@matrix.T*scale).reshape(raw.shape)
    return relink(model,transformed,raw)


def pairing_mixer(model,fold,kappa=KAPPA):
    if kappa==0:
        return None,None
    m=mixing_matrix(model,kappa)
    return m,scale_mixer(model,m,fold)


def modes(degree=HARMONIC_DEGREE):
    return [(l,m) for l in range(degree+1) for m in range(-l,l+1)]


def harmonics(theta,phi,degree=HARMONIC_DEGREE):
    """Real orthonormal spherical harmonics on colatitude theta, azimuth phi."""
    pieces=[]
    for l,m in modes(degree):
        y=sph_harm_y(l,abs(m),theta,phi)
        if m==0:
            pieces.append(y.real)
        else:
            pieces.append(np.sqrt(2)*(-1)**m*(y.real if m>0 else y.imag))
    return np.stack(pieces,axis=-1)


def harmonic_basis():
    theta,phi=np.meshgrid(r1.PHI,r1.THETA,indexing="ij")
    values=harmonics(theta,phi)
    weight=np.sin(theta)
    weight[:,[0,-1]]*=.5
    weight[[0,-1]]=0.
    weighted=np.sqrt(weight.ravel())
    design=values.reshape(-1,values.shape[-1])
    inverse=np.linalg.pinv(design*weighted[:,None])*weighted[None,:]
    return values,inverse


def shell_coefficients(native,q,inverse):
    assert (native>0).all() and (q>0).all(), "rays require positive shell radii"
    return (inverse@np.log(native/q).ravel())[1:]


def ar_parameters(coefficients,hold):
    assert hold in coefficients and len(coefficients)>1
    donors=[x for e,x in coefficients.items() if e!=hold]
    sigma,rho=[],[]
    for degree in range(1,HARMONIC_DEGREE+1):
        first,last=degree**2-1,(degree+1)**2-1
        values=[x[:,first:last] for x in donors]
        a=np.concatenate([x[:-1].ravel() for x in values])
        b_=np.concatenate([x[1:].ravel() for x in values])
        denom=np.linalg.norm(a)*np.linalg.norm(b_)
        sigma.append(np.sqrt(np.mean(np.concatenate([x.ravel() for x in values])**2)))
        rho.append(np.clip(np.dot(a,b_)/denom,0,.99) if denom else 0.)
    return np.asarray(sigma),np.asarray(rho)


def noise_sequence(sigma,rho,length,rng):
    repeat=2*np.arange(1,HARMONIC_DEGREE+1)+1
    s,c=np.repeat(sigma,repeat),np.repeat(rho,repeat)
    innovations=rng.normal(size=(length,len(s)))*s
    out=innovations.copy()
    for i in range(1,length):
        out[i]=c*out[i-1]+np.sqrt(1-c*c)*innovations[i]
    return out


def shell_mask(shell,minutes,center,axes,sites,shares,metric,step,volume=None,ripple=None):
    """Evaluate Q or warped Q on the native lattice, pruning only certified non-winners."""
    profile=shell.profile(minutes)
    scales=shell.axes(profile)
    volume=float(np.exp(shell.log_volume_ratio[0])) if volume is None else volume
    target=int(np.rint(volume/step**3))
    radii=np.cbrt(3*volume*shares/shares.sum()/(4*np.pi))
    metrics=metric/np.cbrt(np.linalg.det(metric))[:,None,None]
    rim=(r1.DIRECTIONS*profile[...,None]*scales)@axes.T
    low=np.floor(np.minimum((1.5*rim).min(axis=(0,1))+center,sites.min(axis=0))/step).astype(int)-2
    high=np.ceil(np.maximum((1.5*rim).max(axis=(0,1))+center,sites.max(axis=0))/step).astype(int)+3
    if ripple is not None and np.any(ripple):
        expand=np.exp(np.max(np.abs(ripple)))
        if expand>1:
            low=np.floor(center/step+expand*(low-center/step)).astype(int)
            high=np.ceil(center/step+expand*(high-center/step)).astype(int)
    else:
        ripple=None
    dims=tuple(high-low)
    lanes=[np.arange(a,z)*step for a,z in zip(low,high,strict=True)]
    yz=np.stack(np.meshgrid(*lanes[1:],indexing="ij"),axis=-1)
    shape_field=np.empty(dims)
    stretch=np.empty(dims) if ripple is not None else None
    for start in range(0,dims[0],8):
        upper=min(start+8,dims[0])
        xyz=np.empty((upper-start,*yz.shape[:2],3))
        xyz[...,0]=lanes[0][start:upper,None,None]
        xyz[...,1:]=yz
        flat=xyz.reshape(-1,3)
        local=(flat-center)@axes/scales
        m=np.linalg.norm(local,axis=1)/r1.radial_at(profile,local)
        if ripple is not None:
            correction=np.exp(-r1.radial_at(ripple,local))
            m*=correction
            stretch[start:upper]=correction.reshape(xyz.shape[:-1])
        shape_field[start:upper]=m.reshape(xyz.shape[:-1])
    # Because each distance is nonnegative, softmin is bounded below by
    # -log(n)/8. Use any target-sized subset as a certified upper cutoff.
    score=.7*shape_field-.3*np.log(len(sites))/8
    cost=score.ravel().copy()
    evaluated=np.zeros(cost.shape,dtype=bool)

    def fill(ids):
        for start in range(0,len(ids),100_000):
            use=ids[start:start+100_000]
            ix=np.unravel_index(use,dims)
            points=np.stack([lane[i] for lane,i in zip(lanes,ix,strict=True)],axis=-1)
            if stretch is not None:
                points=center+(points-center)*stretch.ravel()[use,None]
            acc=np.full(len(use),-np.inf)
            for site,tensor,radius in zip(sites,metrics,radii,strict=True):
                diff=points-site
                sq=np.einsum("ij,jk,ik->i",diff,tensor,diff)
                acc=np.logaddexp(acc,-8*np.sqrt(np.maximum(0.,sq))/radius)
            cost[use]=.7*shape_field.ravel()[use]-.3*acc/8
        evaluated[ids]=True

    enough=min(shape_field.size,max(target+1,int(np.ceil(1.1*target))))
    first=np.argpartition(shape_field.ravel(),enough-1)[:enough]
    fill(first)
    bound=np.partition(cost[first],target-1)[target-1]
    fill(np.flatnonzero(~evaluated&(cost<=bound)))
    mask,adjustment=b.fixed_capacity(cost.reshape(dims),target)
    if adjustment:
        fill(np.flatnonzero(~evaluated))
        mask,adjustment=b.fixed_capacity(cost.reshape(dims),target)
    assert int(mask.sum())==target
    assert all(not mask.take(edge,axis=k).any() for k in range(3) for edge in (0,-1)), "shell reached raster bounds"
    return mask,low,adjustment
