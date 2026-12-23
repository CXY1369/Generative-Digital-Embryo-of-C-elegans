import numpy as np
import pytest

from embryo4d.mainline import level1c as c


def test_training_members_must_be_unique():
    with pytest.raises(AssertionError):
        c.check_training(("A", "A"), 2)


def test_volatility_pools_variances_before_square_root():
    assert c.volatility([1., 9.], [1., 1.]) == pytest.approx(np.sqrt(5.))


def test_subspace_catches_linear_combinations():
    donors = np.array([[1., 0., 0.], [0., 1., 0.], [-1., -1., 0.]])
    basis = c.subspace(donors)
    np.testing.assert_allclose(c.projection_ratio(np.array([[1., 2., 0.], [0., 0., 1.]]), basis), [1., 0.])


def test_elastic_network_preserves_marginal_and_reduces_neighbor_gap_variance():
    xyz=np.array([[0.,0.,0.],[8.,0.,0.],[30.,0.,0.]])
    jac=np.repeat(np.eye(3)[None],3,axis=0)
    sd=np.ones((3,3))
    covariance=c.elastic_correlation(xyz,jac,sd)
    np.testing.assert_allclose(covariance,covariance.T)
    np.testing.assert_allclose(covariance.diagonal(),1.)
    assert np.linalg.eigvalsh(covariance).min()>0
    assert 2-2*covariance[0,3]<2
    np.testing.assert_array_equal(covariance[-3:],np.eye(9)[-3:])
    np.testing.assert_array_equal(c.elastic_correlation(xyz,jac,sd,kappa=0),np.eye(9))


def test_clock_corrects_rounding_and_sister_variance():
    from dataclasses import replace

    rng=np.random.default_rng(25)
    n=90000
    z=rng.normal(size=(n,3))
    z[:,2]=.47*z[:,1]+np.sqrt(1-.47**2)*z[:,2]
    w=np.c_[z[:,0],.2*z[:,0]+np.sqrt(.96)*z[:,1],.2*z[:,0]+np.sqrt(.96)*z[:,2]]
    target=np.rint(w*np.array([.8,.65,.65])+[0.,15.,23.])
    model=c.clock_model(target,(-1,0,0),((1,2),),1.)
    corrected=np.rint(model.draw(np.random.default_rng(11),n))
    naive=np.rint(replace(model,sd=model.observed_sd).draw(np.random.default_rng(11),n))
    reference=target.var(axis=0,ddof=1)
    np.testing.assert_allclose(corrected.var(axis=0,ddof=1),reference,rtol=.05)
    assert np.max(abs(naive.var(axis=0,ddof=1)/reference-1))>.1
    pair=lambda x: (x[:,1]-x[:,2]).var(ddof=1)
    assert pair(corrected)==pytest.approx(pair(target),rel=.05)
    assert pair(naive)>1.10*pair(target)


def fixture():
    from test_mainline_level1b import fitted_fixture

    tree,template,samples=fitted_fixture()
    names=tuple(str(i) for i in range(13))
    truth=dict(zip((*names,"held"),samples,strict=True))
    return tree,names,truth,template


def test_spatial_rescale_relink_and_paired_seed():
    tree,names,truth,template=fixture()
    model=c.fit(tree,names,truth,template,1.,13)
    m,s=c.pairing_mixer(model,2)
    path,marks,duration=model.draw(np.random.default_rng(32),size=6000)
    raw=path.reshape(len(path),-1)
    scaled=c.normalized(raw,model.path_sd.ravel())@m.T*s
    np.testing.assert_allclose(scaled.std(axis=0,ddof=1),model.path_sd.ravel(),rtol=.055)
    m0,s0=c.pairing_mixer(model,2,kappa=0)
    np.testing.assert_array_equal(c.mixed_paths(model,path[:2],m0,s0),path[:2])
    mixed=c.relink(model,scaled.reshape(path.shape)[:15],path[:15])
    for j,p in enumerate(tree.events):
        a,b=tree.children[p]
        f=model.fraction[j]
        base=f*path[:15,a,0]+(1-f)*path[:15,b,0]
        new=f*mixed[:,a,0]+(1-f)*mixed[:,b,0]
        expected=base+model.g[j,:,0]*c.normalized(mixed[:,p,-1]-path[:15,p,-1],model.path_sd[p,-1])
        np.testing.assert_allclose(new,expected,atol=1e-14)
    xyz,shell,closure=model.realize(path[0],marks[0],float(duration[0]))
    verify=model.draw(np.random.default_rng(32),size=6000)
    np.testing.assert_array_equal(path,verify[0])
    np.testing.assert_allclose(np.nansum(xyz.share,axis=1),1.,atol=1e-12)
    np.testing.assert_allclose(closure,0.,atol=1e-12)


def test_held_inputs_do_not_change_fit_or_shell_ar_parameters():
    from dataclasses import replace
    import pickle

    tree,names,truth,template=fixture()
    model=c.fit(tree,names,truth,template,1.,13)
    changed=truth|{"held":replace(truth["held"],position=truth["held"].position+11)}
    alt=c.fit(tree,names,changed,template,1.,13)
    assert pickle.dumps(model,protocol=5)==pickle.dumps(alt,protocol=5)
    rng=np.random.default_rng(5)
    values={e:rng.normal(size=(17,80)) for e in ("held","A","B")}
    a=c.ar_parameters(values,"held")
    k=c.ar_parameters(values|{"held":values["held"]*40},"held")
    np.testing.assert_array_equal(np.stack(a),np.stack(k))


def test_harmonics_and_warped_shell_exclude_monopole_and_preserve_topology():
    from scipy import ndimage
    from test_mainline_level1b import sphere

    z,inverse=c.harmonic_basis()
    w=np.random.default_rng(2026).normal(size=81)*.005
    surface=z@w
    recovered=c.shell_coefficients(np.exp(surface),np.ones_like(surface),inverse)
    np.testing.assert_allclose(recovered,w[1:],atol=1e-13)

    shell=sphere()
    sites=np.array([[-5.,0.,0.],[5.,0.,0.]])
    size=np.array([.45,.55])
    metric=np.repeat(np.eye(3)[None],2,axis=0)
    args=(shell,0.,np.zeros(3),np.eye(3),sites,size,metric,.5)
    a,base,_=c.b.q_shell(*args)
    q,where,_=c.shell_mask(*args,ripple=np.zeros_like(surface))
    np.testing.assert_array_equal(q,a)
    np.testing.assert_array_equal(base,where)
    shifted,_,_=c.shell_mask(*args,ripple=surface)
    assert shifted.sum()==q.sum()
    assert ndimage.label(shifted)[1]==1
    np.testing.assert_array_equal(ndimage.binary_fill_holes(shifted),shifted)
