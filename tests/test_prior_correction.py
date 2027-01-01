import numpy as np
import torch

from m3sgg2.models.one_stage.common.prior_correction import PredicatePrior


def target(obj, attn, spatial, contacting):
    def hot(rows, n):
        out = torch.zeros(len(rows), n)
        for i, cols in enumerate(rows):
            out[i, cols] = 1
        return out
    return {"obj_labels": torch.tensor(obj), "attn_labels": hot(attn, 3),
            "spatial_labels": hot(spatial, 6), "contacting_labels": hot(contacting, 17)}


def prior():
    ts = [target([5, 5, 7], [[0], [0], [1]], [[2], [2, 3], [0]], [[5], [5], [8]]),
          target([5], [[0]], [[2]], [[5, 12]])]
    return PredicatePrior.from_targets(ts, num_obj_classes=10)


def test_counts_and_family_prior():
    p = prior()
    assert p.pairs[5] == 3 and p.pairs[7] == 1
    assert p.counts["attn"][5].tolist() == [3, 0, 0]
    lp = p.log_prior("attn")
    assert abs(lp.mean()) < 1e-12 and lp[0] > lp[1] > lp[2]


def test_object_prior_backs_off_to_family_prior():
    p = prior()
    assert np.allclose(p.log_prior("spatial", lam=1e9)[5], p.log_prior("spatial"))
    assert np.allclose(p.log_prior("spatial", lam=1e9)[9], p.log_prior("spatial"))  # unseen object
    obj5 = p.log_prior("attn", lam=0.1)[5]
    assert obj5[0] - obj5[1] > p.log_prior("attn")[0] - p.log_prior("attn")[1]


def test_adjust_identity_at_tau_zero_and_bounded_shift():
    p = prior()
    z = {"attn": np.zeros((2, 3)), "spatial": np.zeros((2, 6)), "contacting": np.zeros((2, 17))}
    obj = np.array([5, 7])
    same = p.adjust(z, obj, tau=0.0, lam=1.0)
    assert all(np.array_equal(same[f], z[f]) for f in z)
    out = p.adjust(z, obj, tau=1.0, lam=1.0, bound=0.5)
    assert all(np.abs(out[f]).max() <= 0.5 + 1e-12 for f in z)
    # the head class of object 5 (attention 0) is pushed down, the rare classes up
    assert out["attn"][0, 0] < 0 < out["attn"][0, 2]


def test_frequency_baseline():
    p = prior()
    f = p.frequency("contacting", np.array([5, 9]))
    assert f[0, 5] == 1.0 and abs(f[0, 12] - 1 / 3) < 1e-12
    assert abs(f[1, 5] - 3 / 4) < 1e-12  # object 9 never seen: family rate over all 4 pairs
