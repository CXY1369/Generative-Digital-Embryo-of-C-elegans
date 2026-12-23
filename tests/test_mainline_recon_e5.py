import numpy as np
import pytest

from embryo4d.mainline import recon_e5 as e5


def test_normal_correction_preserves_axis_aligned_faces():
    x=np.ones((14,14,14),dtype=np.uint8)
    x[7:]=2
    result,qc=e5.normal_areas(x,{1:"a",2:"b"},{("a","b")})
    # Gaussian information from the outer edges may tilt the boundary.
    assert 0 < result["a","b"] <= 14*14*.25**2
    padded=np.pad(x,8,mode="edge")
    metric,qc=e5.normal_areas(padded,{1:"a",2:"b"},{("a","b")})
    assert 0.95*30*30*.25**2 < metric["a","b"] <= 30*30*.25**2
    assert qc["selected_faces"] == 30*30


def test_normal_correction_reduces_oblique_faces_without_rethreshold():
    i,j,k = np.indices((20,20,20))
    data=np.where(i+j<20,1,2).astype(np.uint8)
    area,qc=e5.normal_areas(data,{1:"ABa",2:"P2"},{("ABa","P2")})
    raw=qc["selected_faces"]*.25**2
    assert .60*raw < area["ABa","P2"] < .85*raw
    assert ("ABa","P2") in area
    assert e5.normal_areas(data,{1:"ABa",2:"P2"},set())[0]=={}


def test_full_metric_inverse_covariance_has_unit_determinant():
    a=np.pi/4
    axes=np.array([[np.cos(a),-np.sin(a),0.],[np.sin(a),np.cos(a),0.],[0.,0.,1.]])
    cov=(axes*np.array([9.,4.,1.]))@axes.T
    metric=e5.full_metric(cov)
    assert np.linalg.det(metric)==pytest.approx(1.)
    assert np.allclose(metric@cov,np.eye(3)*np.cbrt(36))
    assert abs(metric[0,1])>0.


def test_true_box_convexity_and_exact_centroid_boundary_distance():
    mask=np.ones((4,5,6),dtype=bool)
    assert e5.convexity(mask)==pytest.approx(1.)
    assert e5.boundary_position(mask,[1.5,2.,2.5])==(True,False,2.)
    assert e5.boundary_position(mask[1:],[0.,1.,2.])==(True,True,.5)
    assert e5.boundary_position(mask,[-.75,1.,2.])==(False,True,.25)


def test_feedback_only_moves_named_sites_with_observed_output():
    sites=np.array([[1.,2.,3.],[4.,5.,6.]])
    actual=np.array([[0.,2.,2.],[np.nan,np.nan,np.nan]])
    assert np.allclose(e5.feedback(sites,actual),[[2.,2.,4.],[4.,5.,6.]])


@pytest.mark.parametrize("valid,conditions,expected",[
    (False,(True,True,True,True),"不可判"),
    (True,(True,True,True,True),"1"),
    (True,(False,True,True,True),"2"),
    (True,(False,False,True,True),"3"),
    (True,(False,False,False,True),"4"),
    (True,(False,False,False,False),"5"),
])
def test_first_eligible_branch(valid,conditions,expected):
    assert e5.pick_branch(valid,conditions)==expected


def test_branch_halving_requires_no_increase_in_total():
    assert e5.halved(.5,1.,1.,1.)
    assert not e5.halved(.4,1.01,1.,1.)
    assert not e5.halved(.51,.5,1.,1.)
