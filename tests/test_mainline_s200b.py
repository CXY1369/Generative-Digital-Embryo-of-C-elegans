"""Synthetic acceptance checks for the Step 2a code and protocol."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from embryo4d.mainline import s200 as S
from embryo4d.mainline import s200b as B


def test_49_knots_and_known_folded_path():
    assert B.KNOTS == 49
    tree = S.Tree.read({"names":S.ROOTS,"children":{}})
    fraction = np.linspace(0.,1.,49)
    path = np.stack((fraction,1.-abs(2*fraction-1),np.zeros(49)),axis=1)
    values = np.repeat(path[:,None],len(tree.names),axis=1)
    nodes,_,_ = S.encode_paths(tree,None,values,np.full(len(tree.names),48*S.DT),B.KNOTS)
    assert nodes.shape==(len(tree.names),49,3)
    f = 13
    reconstructed = S.lookup_path(tree,np.full(len(tree.names),48*S.DT),nodes,np.arange(4),f,
                                  np.zeros(4,dtype=int),np.full(4,np.inf),48)
    np.testing.assert_allclose(reconstructed,values[f])


def test_rotated_ellipsoid_gives_lower_cost_along_length():
    angle = np.pi/3
    rotation = np.array([[np.cos(angle),-np.sin(angle),0.],
                         [np.sin(angle),np.cos(angle),0.],
                         [0.,0.,1.]])
    x = np.indices((23,23,23))-11
    label = (sum((u/r)**2 for u,r in zip(x,(8,4,4),strict=True))<=1.).astype(np.int32)
    ids,cov = B.moment_rows(label,rotation)
    assert ids.tolist()==[1]
    metric = B.shape_matrix([cov[0]]*5)
    assert np.linalg.det(metric)==pytest.approx(1.)
    a,b = rotation.T[:2]
    assert a@metric@a < b@metric@b
    np.testing.assert_allclose(B.shape_matrix([]),np.eye(3))


def test_volume_scaling_and_interpolation():
    x,source = B.interpolate_volume(np.arange(6),[np.nan,40,1,80,np.nan,np.nan])
    np.testing.assert_allclose(x,[40,40,60,80,80,80])
    assert source.tolist()==[1,0,1,0,1,1]
    fit = B.ShapeFit(("A","B"),None,{},{"MS":[(np.array([0,1]),np.array([.1,.2]))]})
    frame = B.FrameTrack(("D","MS"),np.zeros((2,3)),np.array([0,1]),np.array([5.,np.nan]),None,None)
    _,target = fit.for_frame(frame,100)
    np.testing.assert_allclose(target,[20.,80.])
    assert target.sum()==pytest.approx(100.)
    with pytest.raises(S.Stop,match="MS"):
        B.ShapeFit((),None,{},{}).for_frame(frame,100)


def test_partition_has_free_exterior_and_conserves_targets():
    raw = np.zeros((17,17,17),dtype=int)
    points = (np.indices(raw.shape).reshape(3,-1).T-8).astype(np.float32)*B.SPACING
    grid = SimpleNamespace(raw=raw,points=points,center=np.zeros(3))
    sites = np.array([[-1.28,.047,-.016],[1.28,-.023,.061]])
    metric = np.broadcast_to(np.eye(3),(2,3,3))
    target = np.full(2,81.)
    fit = B.solve(grid,np.ones(len(points),dtype=bool),sites,metric,target)
    assert set(np.unique(fit.label))=={0,1,2}
    assert np.all(np.abs(fit.actual-target)<=B.tolerance(target))
    assert (fit.label>0).sum()==fit.actual.sum()
    assert fit.label[0,0,0]==0
    assert fit.evaluations[0]<=150 and fit.evaluations[1]<=60


def paired_frames():
    true = pd.DataFrame([dict(embryo="Sample04",frame=f,E=.04,Ea=.04,Ep=.04,
                              P4=.04,MS=.04,D=.04,time_min=f*S.DT) for f in range(10,15)])
    model = true.copy()
    return true,model


def test_mask_breaks_three_frames_and_keeps_true_values():
    truth,model = paired_frames()
    truth.loc[2,"P4"] = np.nan
    masked = B.masked_model(truth,model)
    assert S.first_persistent(masked.frame,masked.P4,.10) is None
    assert S.first_persistent(model.frame,model.P4,.10)==10
    model.loc[1,"D"] = np.nan
    assert pd.notna(truth.loc[1,"D"])


def test_one_missing_E_branch_is_not_replaced_by_other_branch():
    truth,model = paired_frames()
    truth.loc[2,"Ep"] = np.nan
    masked = B.masked_model(truth,model)
    record = {"Sample04":{"frame_zero":0}}
    cell = pd.DataFrame([dict(cell="E",embryo="Sample04",division_first_daughter_frame=10)])
    timing = B.ingress_events(masked,record,cell).query("threshold==.10").set_index("lineage")
    assert timing.loc["Ea","event_frame"]==10
    assert pd.isna(timing.loc["E","event_frame"])
    assert timing.loc["E","status"]=="unmeasurable"


def test_complete_roster_accepts_late_cell_outside_step1():
    nuclei = pd.DataFrame([dict(frame=f,cell=n,ap=0.,lr=0.,dv=0.)
                          for f in range(1,14) for n in ("E","late_extra")])
    segmented = nuclei.assign(n_voxels=80)
    tracks = B.full_tracks(nuclei,segmented,{"stage_frames":{"24":1,"200":1}})
    assert tracks.frames[13].names==("E","late_extra")
    assert B.split_indices(tracks.frames[13].names,("E",))==["late_extra"]


def test_holdout_shape_and_volume_changes_do_not_influence_kappa(monkeypatch):
    monkeypatch.setattr(S,"fit_template",lambda x:tuple(x))
    age = np.array([0])
    moments = {"a":{"E":(age,np.eye(3)[None])}, "held":{"E":(age,np.eye(3)[None]*100.)}}
    shares = {"a":{"E":(age,np.array([.1]))},"held":{"E":(age,np.array([.9]))}}
    shells = {"a":"train","held":"validation"}
    a = B.fit_shapes(shells,moments,shares,("a",),forbidden=("held",))
    moments["held"]["E"] = age,np.eye(3)[None]*10000
    shares["held"]["E"] = age,np.array([.5])
    b = B.fit_shapes(shells,moments,shares,("a",),forbidden=("held",))
    f = B.FrameTrack(("E","D"),np.zeros((2,3)),np.zeros(2,dtype=int),np.array([np.nan,90]),None,None)
    m1,v1 = a.for_frame(f,100.)
    m2,v2 = b.for_frame(f,100.)
    np.testing.assert_array_equal(m1,m2)
    np.testing.assert_array_equal(v1,v2)
    error = np.broadcast_to(np.array([.103,.10201,.101,.1,.104]),(2,4,5))
    assert B.score_kappa(error)[0]==1.02
    with pytest.raises(S.Stop,match="overlapping"):
        B.fit_shapes(shells,moments,shares,("held",),forbidden=("held",))


def test_lock_mismatch_stops_execution(tmp_path,monkeypatch):
    p = tmp_path/"lock.json"
    with pytest.raises(S.Stop,match="run lock first"):
        B.verify_lock(tmp_path,tmp_path,tmp_path,tmp_path)
    p.write_text(json.dumps({"rules":[49]}))
    monkeypatch.setattr(B,"lock_payload",lambda *args:{"rules":[49]})
    assert B.verify_lock(tmp_path,tmp_path,tmp_path,tmp_path)==S.digest(p)
    monkeypatch.setattr(B,"lock_payload",lambda *args:{"rules":[5]})
    with pytest.raises(S.Stop,match="lock mismatch"):
        B.verify_lock(tmp_path,tmp_path,tmp_path,tmp_path)
