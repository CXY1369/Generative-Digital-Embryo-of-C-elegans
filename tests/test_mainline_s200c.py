"""Synthetic checks for the immutable continuous-time query and scoring protocol."""
from types import SimpleNamespace

import numpy as np
import pytest

from embryo4d.mainline import s200 as S,s200b as B,s200c as C


def binary_tree():
    active = list(S.ROOTS)
    tree = {}
    names = set(active)
    for _ in range(6):
        nxt = []
        for name in active:
            kids = (name+"a",name+"p")
            tree[name] = kids
            nxt.extend(kids)
        names.update(nxt)
        active = nxt
    return S.Tree.read({"names":sorted(names),"children":tree})


def clock_fixture():
    tree = binary_tree()
    marks = np.full(len(tree.names),np.log(3*C.DT))
    marks[tree.roots] = np.array([1.,1.,3.,4.])
    unknown = tree.daughters[:,0]<0
    marks[unknown] = 0.
    share = S.propagated_shares(tree,np.zeros((1,4)),np.zeros((1,len(tree.internal))))[0]
    return tree,marks,unknown,share


def test_unknown_never_divides_first_event_phase_and_photo_roster():
    tree,marks,unknown,share = clock_fixture()
    v = C.continuous_clock(tree,marks,unknown,share)
    assert np.isposinf(v.end[unknown]).all()
    assert not v.issues
    d = C.DT/2
    assert next(iter(v.events))==d
    assert len(v.events[d])==2
    assert len(v.alive(0.))==4
    assert len(v.alive(d))==6
    assert len(v.alive(C.DT))==6
    for k,f in v.stages.items():
        assert len(v.alive((f-1)*C.DT))<k<=len(v.alive(f*C.DT))


def test_close_events_and_target_mass_at_division():
    tree,marks,unknown,share = clock_fixture()
    root = tree.roots[0]
    a,b = tree.daughters[root]
    marks[a] = np.log(.005)
    v = C.continuous_clock(tree,marks,unknown,share)
    assert not v.issues
    assert v.birth[a]==v.end[root]
    assert v.end[a]==pytest.approx(v.birth[a]+.005)
    assert a in v.alive(v.birth[a]) and a not in v.alive(v.end[a])
    for moment,parents in v.events.items():
        for m in parents:
            kids = tree.daughters[m]
            # Shell volume cancels for both sides at the very same moment.
            for volume in (7.3,18304.+moment):
                one = volume*share[m]/C.H**3
                two = (volume*share[kids]/C.H**3).sum()
                assert abs(two-one)/one<=1e-10
    share[a] = -1.
    assert "share_conservation" in C.continuous_clock(tree,marks,unknown,share).issues


def small_query():
    tree = S.Tree.read({"names":sorted((*S.ROOTS,"Ea","MS")),"children":{"EMS":("Ea","MS")}})
    root = tree.names.index("EMS")
    kids = tree.daughters[root]
    t = C.DT/3
    ed = np.full(len(tree.names),np.inf)
    bt = np.zeros(len(tree.names))
    bt[kids] = t
    ed[root] = t
    share = S.propagated_shares(tree,np.zeros((1,4)),np.zeros((1,1)))[0]
    clock = C.Clock(bt,ed,{24:0,51:1,102:2,150:2,200:2},{t:[root]},())
    shape = np.ones((3,*C.level1.DIRECTIONS.shape[:2]))
    template = S.Template(shape,np.array([140.,144.,150.]),
                          np.array([[3.4,3.,3.],[3.5,3.,3.],[3.6,3.,3.]]),S.radial_volume(shape))
    n = len(tree.names)
    path = np.zeros((n+1,C.KNOTS,3))
    path[tree.roots,:,0] = np.array([-2.1,-.5,1.,2.2])[:,None]
    path[n] = path[root]
    path[kids,:,0] = [1.]
    path[kids[0],:,1] = -.85
    path[kids[1],:,1] = .85
    case = C.Case(0,"fixture",0,path,np.zeros(4),share,clock)
    model = C.QueryModel(tree,template,np.full(n,10.))
    fold = C.Fold(model,{},[],[],())
    return C.Query(case,fold),case,fold,root,kids,t


def test_root_and_nonroot_anchors_short_life_midpoint():
    q,_,_,root,kids,_ = small_query()
    assert q.left[root]==0
    np.testing.assert_allclose(q.left[kids],q.case.clock.birth[kids]+C.DT/2)
    assert q.right[root]<q.left[root]
    ans = C.short_anchor(.3,np.array([0.,.7,.8]),np.array([.7,.6,np.inf]),
                         np.array([True,True,False]),np.array([3.,3.,3.]))
    np.testing.assert_allclose(ans,[.3/.7,.5,0.])
    assert q.short_span[root]


def test_shell_exact_at_photos_log_volume_between_and_clamps():
    q,case,fold,*_ = small_query()
    tpl = fold.model.template
    for f in range(3):
        s = C.shell_at(tpl,case.size,f*C.DT)
        np.testing.assert_array_equal(s.profile,tpl.profiles[f])
        np.testing.assert_array_equal(s.scale,tpl.scaling(f,case.size))
        assert s.volume==tpl.volume[f]
    assert C.shell_at(tpl,case.size,C.DT/2).volume==pytest.approx(np.sqrt(tpl.volume[0]*tpl.volume[1]))
    np.testing.assert_array_equal(C.shell_at(tpl,case.size,4*C.DT).scale,tpl.scaling(2,case.size))


def test_interpolated_shape_is_spd_with_unit_determinant():
    mats = np.stack((np.diag([4.,1.,.25]),np.diag([1.,3.,1/3])))
    out = C.blend_moment(1.,[0.,2.],mats)
    metric = B.shape_matrix([out]*5)
    assert np.all(np.linalg.eigvalsh(metric)>0)
    assert np.linalg.det(metric)==pytest.approx(1.)
    np.testing.assert_array_equal(C.blend_moment(-5.,[0.,2.],mats),mats[0])


def test_photo_matches_exactly_one_round_and_centroid_result():
    q,*_ = small_query()
    t = C.DT
    s = q.state(t)
    allowed = q._domain(s.shell)
    initial = q._partition(s,s.path,allowed)
    xyz = q._summarize(s,initial,offset_only=True)
    expected = q._partition(s,np.where(np.isfinite(xyz),xyz,s.path),allowed)
    result = q(t)
    np.testing.assert_array_equal(result.labels,expected.label)
    np.testing.assert_array_equal(result.positions,result.final.xyz)


def test_alignment_junction_continuity_and_sequential_query_independence():
    q,case,fold,m,kids,d = small_query()
    eps = 1e-7
    left = q.state(d-eps)
    right = q.state(d+eps)
    p = q.aligned(left,0)[np.flatnonzero(left.ids==m)[0]]
    k = [np.flatnonzero(right.ids==i)[0] for i in kids]
    r = q.aligned(right,0)[k]
    np.testing.assert_allclose(p,(case.share[kids]/case.share[m])@r,atol=1e-5)
    ticks = [0,2,4,7,12,13,24]
    first = {j:q(C.tick_time(j)).labels for j in ticks}
    another = C.Query(case,fold)
    for j in reversed(ticks):
        np.testing.assert_array_equal(another(C.tick_time(j)).labels,first[j])
    np.testing.assert_array_equal(C.Query(case,fold)(C.tick_time(7)).labels,first[7])


def test_crossing_timing_gap_already_low_and_never():
    assert C.crossing([0,1,2],[.5,np.nan,.0],.25)==dict(status="occurred",time_min=1.,gap_min=2.)
    assert C.crossing([0,1],[np.nan,.09],.1)["status"]=="already_low"
    assert C.crossing([0,1],[.5,.3],.1)["status"]=="not_occurred"
    assert C.crossing([0,1],[np.nan,np.nan],.1)["status"]=="unmeasurable"


def test_middle_jump_is_seen_despite_identical_endpoints():
    from collections import defaultdict
    tree = SimpleNamespace(names=["E"])
    clock = SimpleNamespace(events={})
    def point(t,x,f):
        return SimpleNamespace(state=SimpleNamespace(ids=np.array([0]),time=t),
                               final=SimpleNamespace(xyz=np.array([[x,0.,0.]]),
                                                     exposure=np.array([f,0,0,.5,0,0,0])))
    a,b,c = point(0,0,.2),point(1,2,.35),point(2,0,.2)
    g,top = defaultdict(C.empty_group),[]
    C.measure_moves((a,b,c),tree,clock,g,top)
    assert g[0]["big"]==g[0]["reverse"]==g[0]["E_flash"]==1
    assert top[0]["distance_um"]==2.


def test_held_donor_cannot_change_training_shapes():
    tree,*_ = clock_fixture()
    a = np.array([0,1])
    m = {"Train":{"ABa":(a,np.stack((np.eye(3),np.eye(3))))},
         "Held":{"ABa":(a,np.stack((np.eye(3),np.eye(3))))}}
    birth = {"Train":{"ABa":-1},"Held":{"ABa":0}}
    donor = C.fit_donors(m,birth,("Train",),("Held",),tree)
    m["Held"]["ABa"] = a,m["Held"]["ABa"][1]*300
    same = C.fit_donors(m,birth,("Train",),("Held",),tree)
    np.testing.assert_equal(donor,same)
    assert len(donor["ABa"])==1
    with pytest.raises(S.Stop,match="overlap"):
        C.fit_donors(m,birth,("Train","Held"),("Held",),tree)


def test_lock_mismatch_stops_before_computation(tmp_path,monkeypatch):
    path = tmp_path/"lock.json"
    with pytest.raises(S.Stop,match="run lock"):
        C.verify_lock(tmp_path,tmp_path,tmp_path,tmp_path,tmp_path)
    path.write_text('{"purpose":200}')
    monkeypatch.setattr(C,"lock_payload",lambda *a:{"purpose":200})
    assert C.verify_lock(tmp_path,tmp_path,tmp_path,tmp_path,tmp_path)==S.digest(path)
    monkeypatch.setattr(C,"lock_payload",lambda *a:{"purpose":100})
    with pytest.raises(S.Stop,match="mismatch"):
        C.verify_lock(tmp_path,tmp_path,tmp_path,tmp_path,tmp_path)
