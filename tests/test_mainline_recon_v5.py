import numpy as np
import pandas as pd

from embryo4d.mainline import recon_ceiling as rc, recon_v2 as v2, recon_v4 as v4, recon_v5 as v5


def test_unity_and_common_scale_preserve_partition():
    domain = np.ones((15, 12, 10), dtype=bool)
    sites = np.array([[.9, .7, 1.1], [2.6, 2., 1.4]])
    target = np.array([743, 1057])
    base = v4.metric(v4.log_shape(np.array([np.diag([3., 2., 1.]), np.diag([2., 3., 2.])])), 1.)
    def partition(metric):
        return v2.anisotropic(domain, sites, target, metric)[0]
    expected = partition(base)
    assert np.array_equal(expected, partition(v5.scale_metric(base, np.ones(2))))
    assert np.array_equal(expected, partition(v5.scale_metric(base, np.full(2, 2.4))))


def test_cached_moments_match_direct_face_objective():
    i, j, k = np.indices((15, 14, 13))
    grid = np.where(i + j < 14, 1, 2)
    sites = np.array([[1., 1.2, 1.4], [2.6, 2.4, 1.5]])
    metric = np.array([np.diag([1.2, .8, 1.]), np.eye(3)])
    a, b = rc.interface_faces(grid)
    x = (np.asarray(np.unravel_index(a, grid.shape)).T +
         np.asarray(np.unravel_index(b, grid.shape)).T) * rc.GRID / 2
    scale, intercept = np.array([.73, 1.27]), np.array([-.15, .15])
    q = np.einsum("fni,nij,fnj->fn", x[:, None] - sites, metric, x[:, None] - sites) / 2.
    direct = np.mean((q @ (scale * [1, -1]) - (intercept[0] - intercept[1])) ** 2)
    h = v5.face_system(v5.pair_moments(grid), sites, metric, 2.)
    params = np.r_[scale, intercept]
    assert np.isclose(params @ h @ params, direct, atol=1e-12)


def test_known_scale_order_and_bending_side():
    shape = (65, 57, 57)
    x = np.moveaxis(np.indices(shape), 0, -1) * rc.GRID
    sites = np.array([[5.5, 7., 7.], [8., 7., 7.]])
    scales = np.array([.7, 1.3])
    d = ((x[..., None, :] - sites) ** 2).sum(-1) * scales
    labels = (np.argmin(d, axis=-1) + 1).astype(np.uint8)
    fitted, _ = v5.fit_scale(v5.pair_moments(labels), sites, np.repeat(np.eye(3)[None], 2, axis=0), 4.)
    assert fitted[1] > fitted[0]
    np.testing.assert_allclose(fitted, scales, atol=.08)
    # For s2>s1, the second cell's pairwise minimum is the interior of a sphere.
    center = (scales[1]*sites[1]-scales[0]*sites[0])/(scales[1]-scales[0])
    r = np.sqrt(scales.prod())*np.linalg.norm(sites[1]-sites[0])/(scales[1]-scales[0])
    assert labels[(40, 28, 28)] == 2
    radial_error = ((x-center)**2).sum(-1) - r*r
    disagrees = (labels == 2) ^ (radial_error < 0)
    assert np.all(np.abs(radial_error[disagrees]) < 1e-12)
    from embryo4d.mainline.exam_a_metrics import cell_geometry
    geometry = cell_geometry(labels, {1:"A", 2:"B"}, rc.GRID, None)
    assert geometry["B"]["sphericity"] > geometry["A"]["sphericity"]


def test_isolated_cell_and_component_bounds():
    i,j,k=np.indices((24,18,16))
    lab=np.where(i<8,1,np.where(i<16,2,0))
    lab[20:,2:8,3:10]=3
    sites=np.array([[.8,2.,2.],[2.8,2.,2.],[5.4,1.,1.7]])
    s,b=v5.fit_scale(v5.pair_moments(lab),sites,np.repeat(np.eye(3)[None],3,axis=0),4.)
    assert s[2]==1 and b[2]==0
    assert np.isclose(s[:2].mean(),1) and np.isclose(b[:2].mean(),0)
    a=v5.apply_scales(np.array([5.,-4.,0.]),np.array([True,True,False]))
    assert a[2]==1 and np.isclose(a.mean(),1,atol=1e-12)
    assert np.all((a>=.3)&(a<=2.5))


def test_future_division_and_target_measurements_are_excluded():
    observations={1:["A"],2:["A","B"],3:["A","B"],4:["A","B"]}
    changing=observations | {4:["A","B1","B2"]}
    left=v5.seen_ages(observations,1.39)
    right=v5.seen_ages(changing,1.39)
    assert np.isnan(left[3,"A"]) and left[3,"B"]==right[3,"B"]==1.39
    records=[]
    for e in range(9):
        for t,age in enumerate((0.,1.39,2.78)):
            for c in ("A","B"):
                l=.1*age if c=="B" else np.nan
                records.append(dict(embryo=f"e{e}", frame=t, band="4–8", cell=c, age=age,
                    s=(.7 if c=="A" else 1.3), l00=l, l01=0.,l02=0.,l11=-l,l12=0.,l22=0.))
    a=pd.DataFrame(records)
    b=a.copy()
    b.loc[b.embryo=="e0",["s","l00","l11"]]=9.
    pd.testing.assert_frame_equal(v5.fit_age(a,"e0"),v5.fit_age(b,"e0"))
    pd.testing.assert_frame_equal(v5.fit_cell_scales(a,"e0"),v5.fit_cell_scales(b,"e0"))
    age=v5.fit_age(a,"e0")
    row=age[(age.cell=="B")].iloc[0]
    assert row.slope_donors==8
    assert np.isclose(row.l00,.1)
    log=np.zeros((3,3)); slope=np.diag([.1,-.1,0.])
    current_left=v5.age_adjustment(log,slope,left[3,"B"],1.39,0.,2.78)
    current_right=v5.age_adjustment(log,slope,right[3,"B"],1.39,0.,2.78)
    np.testing.assert_array_equal(current_left,current_right)
    scale=np.array([1.3])
    t=v4.metric(current_left[None],1.)
    np.testing.assert_array_equal(v5.scale_metric(t,scale),v5.scale_metric(v4.metric(current_right[None],1.),scale))


def test_sphere_curvature_and_enclosure_geometry():
    grid,expected=v5.sphere_fixture(8.,(.03,-.05,.07))
    result=v5.mechanism(grid,{1:"inside",2:"outside"},np.ones_like(grid,bool),np.zeros_like(grid,bool))
    assert result["inside"]["enclosed"] and result["outside"]["cavity"]
    assert abs(result["inside"]["curvature"]-expected) / expected < .15
    assert result["outside"]["curvature"] < 0
