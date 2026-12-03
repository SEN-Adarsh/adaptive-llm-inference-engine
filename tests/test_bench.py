from bench.replay import summarize, trace
from adaptive_engine.policy import Controller


def test_deadlines():
    rows = [dict(kind="short", at=0, dispatch=0, end=1, status="complete",
                 deliveries=[{"at": .25}, {"at": .5}]),
            dict(kind="short", at=.2, dispatch=.8, end=1, status="complete", deliveries=[{"at": 1}]),
            dict(kind="long", at=.5, dispatch=.6, end=2, status="rejected", deliveries=[])]
    result = summarize(rows, 2, .3, .2)
    assert result["met"] == 1 and result["goodput"] == .5
    assert trace(1,"dev",2,8) == trace(1,"dev",2,8)
    assert trace(1,"dev",2,8) != trace(1,"heldout",2,8)


def test_policy():
    policy = Controller(dict(table={"0/0":{"2":3, "0":1}}, ablation="none", dwell=2, wait_ms=50))
    assert policy.choose([0,2],1,0,.1,0) == 2
    assert policy.choose([0,2],1,0,.1,51) == 0
    assert policy.choose([0,2],8,0,.1,0) == 0
