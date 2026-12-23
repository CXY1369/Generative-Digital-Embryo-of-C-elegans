import numpy as np

from embryo4d.mainline import recon_ceiling as rc, recon_v2 as v2, recon_v4 as v4
from embryo4d.mainline.recon_e5 import normal_areas


def rotate():
    angle=.38
    return np.array([[np.cos(angle),-np.sin(angle),0.],
                     [np.sin(angle),np.cos(angle),0.],[0.,0.,1.]])


def test_shell_formula_matches_a2c_and_o_at_half_strength():
    shell=rotate()
    cov=np.array([shell@np.diag([9.,4.,1.])@shell.T,np.diag([5.,2.,1.])])
    ratio=np.sqrt(np.diagonal(shell.T@cov@shell,axis1=-2,axis2=-1))
    ratio/=np.prod(ratio,axis=1)[:,None]**(1/3)
    want=v2.a2_metrics(shell,ratio,.5)
    actual=v4.shell_metric(shell,ratio,.5)
    measured=v4.metric(v4.log_shape(np.eye(3)[None]*ratio[:,None,:]**2),.5)
    assert np.allclose(actual,want,rtol=0,atol=1e-14)
    assert np.allclose(actual,shell@measured@shell.T,rtol=0,atol=1e-14)


def test_right_handed_gauge_preserves_the_reconstructed_partition():
    shape=np.ones((12,10,8),dtype=bool)
    sites=np.array([[.9,.8,.7],[2.1,1.2,1.3]])
    cov=np.array([rotate()@np.diag([5.,2.,1.])@rotate().T,np.diag([3.,2.,1.])])
    matrix=v4.log_shape(cov)
    s=np.diag(v4.RIGHT_SIGNS[1])
    raw=v4.metric(matrix,.5)
    transformed=v4.rotate_metric(s,s@matrix@s,.5)
    target=np.array([480,480])
    before=v2.anisotropic(shape,sites,target,raw)[0]
    after=v2.anisotropic(shape,sites,target,transformed)[0]
    assert np.array_equal(before,after)


def test_rotating_the_lattice_by_a_proper_sign_change_rotates_partition():
    domain=np.ones((14,10,8),dtype=bool)
    domain[:3,:2,:]=False
    sites=np.array([[.83,.82,.73],[2.51,1.28,1.31]])
    cov=np.array([rotate()@np.diag([4.,2.,1.])@rotate().T,np.diag([2.,3.,1.])])
    metric=v4.metric(v4.log_shape(cov),.5)
    change=np.diag([-1.,-1.,1.])
    opposite=sites@change+np.array([13.,9.,0.])*rc.GRID
    n=int(domain.sum())
    targets=np.array([n*3//7,n-n*3//7])
    first=v2.anisotropic(domain,sites,targets,metric)[0]
    second=v2.anisotropic(domain[::-1,::-1],opposite,targets,change@metric@change)[0]
    assert np.array_equal(first[::-1,::-1],second)


def dummy():
    points={("4–8",x):np.array(y) for x,y in {"ABa":(1.,.3,.4),"P2":(-.5,1.,-.2),"EMS":(-.3,-.7,1.)}.items()}
    L=v4.log_shape(rotate()@np.diag([8.,3.,1.])@rotate().T)
    return points,L


def test_random_proper_signs_recover_tilted_mean_and_exclude_target():
    points,L=dummy()
    rng=np.random.default_rng(2121)
    skeletons={"Sample07":points}
    tensors={"Sample07":{("4–8","ABa"):L+np.diag([-5.,5.,0.])}}
    for i in range(8,15):
        s=np.asarray(v4.RIGHT_SIGNS[int(rng.integers(4))])
        skeletons[f"Sample{i:02}"]={k:s*x for k,x in points.items()}
        tensors[f"Sample{i:02}"]={("4–8","ABa"):np.diag(s)@L@np.diag(s)}
    signs,sgn,mean,counts,_=v4.loo_tensor("Sample07",skeletons,tensors)
    assert "Sample07" not in signs
    assert counts[("4–8","ABa")]==7
    assert np.allclose(np.diag(sgn)@mean[("4–8","ABa")]@np.diag(sgn),L)


def test_normal_readout_matches_e5_and_keeps_native_support():
    i,j,k=np.indices((18,17,16))
    grid=np.where(i+j<17,1,2).astype(np.uint8)
    names={1:"ABa",2:"P2"}
    known={("ABa","P2")}
    actual=v4.face_readouts(grid,names,np.ones(grid.shape,dtype=bool))
    want,_=normal_areas(grid,names,known)
    assert np.isclose(actual["normal"][0]["ABa","P2"],want["ABa","P2"],atol=1e-12)
    assert actual["faces"]==int(rc.GRID**-2*sum(actual["orthogonal"][0].values()))


def test_calibration_criteria_are_joint_and_frozen():
    good={"plane": (.03,.06),"sphere": (.02,.03),"large_small": (.10,.9)}
    assert v4.calibration_pass(good)
    assert not v4.calibration_pass(good|{"sphere": (.02,.06001)})


def test_gate_priority_simple_candidate_and_retention():
    assert v4.ordered_decision(False,2,2,{"SM1":True},{"FM1":True})==(0,None)
    assert v4.ordered_decision(True,.199,1,{"SM1":True},{})==(1,None)
    assert v4.ordered_decision(True,1,1,{"SM1":True,"FM1":True},{})==(2,"SM1")
    assert v4.ordered_decision(True,1,1,{},{"FM05":True,"FM1":True})==(3,"FM05")
    assert v4.ordered_decision(True,1,1,{},{})==(4,None)


def test_factorial_uses_difference_of_differences():
    values={}
    for method,(direction,source,strength) in v4.ARMS.items():
        d,s,k=(int(direction=="F"),int(source=="O"),int(strength==1))
        values[method] = 10 + 2*d + 3*s + 5*k + 7*d*s
    effects=v4.factorial(values)
    assert effects == {"direction":5.5,"source":6.5,"strength":5.,
                       "direction:source":7.,"direction:strength":0.,"source:strength":0.}
