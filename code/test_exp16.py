"""Unit tests for exp16 (tiny random Qwen3 target + toy EAGLE-3 head, fp32): the full and scratch arms train (loss falls),
full keeps the published rows frozen, scratch starts from random weights with every row free, the epoch checkpoint
resumes exactly, and a trained arm in the exp13 loop reproduces plain greedy decoding.

Run:  python -u code/test_exp16.py
"""
import copy
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp13_adaptive_baselines as x13  # noqa: E402
import exp16_repair_vs_retrain as x16  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402
from test_exp10_tt import toy_head  # noqa: E402
from test_exp13 import tiny  # noqa: E402

D = x13.DEVICE


def main():
    e.NEW_TOKENS = 60
    model = tiny(0)
    for p in model.parameters():
        p.requires_grad_(False)
    head, cfg = toy_head()
    head.__dict__["embed"] = model.get_input_embeddings()
    head = head.float()
    for p in head.parameters():
        p.requires_grad_(False)
    pub = copy.deepcopy(head)
    pub.__dict__["embed"] = model.get_input_embeddings()
    e.load_head = lambda repo, embed: (copy.deepcopy(pub), cfg)  # "published" head for the full arm
    x16.FULL_LR = x16.SCRATCH_LR = 1e-2
    x16.x10.LR = 1e-2
    ids = torch.arange(20, device=D)  # 12 published rows + 8 new = the whole toy vocabulary (CE floor ~ 0)
    vs = {a: x16.build_arm(a, head, cfg, "toy", model.get_input_embeddings(), ids) for a in x16.ARMS}
    assert int(vs["full"].frozen.sum()) == 12 and int(vs["scratch"].frozen.sum()) == 0
    assert torch.equal(vs["full"].head.fc.weight, pub.fc.weight)
    assert not torch.equal(vs["scratch"].head.fc.weight, pub.fc.weight)
    W0 = vs["full"].W.detach().clone()

    seq = torch.tensor([1, 5, 7, 3, 9, 2, 4, 4, 8, 11, 6, 2, 13, 14, 3, 5], device=D)
    P, n = 4, len(seq)
    starts = x16.x10.choose_starts(P, n)
    feats, tlog = x16.m.target_part(model, seq, P)
    # the tiny random target is nearly uniform (entropy ~2.4 = the CE floor); use a sharp synthetic teacher instead
    tlog = 10 * torch.randn(tlog.shape, generator=torch.Generator().manual_seed(0)).to(D)
    for v in vs.values():
        v.bad = 0
    for _ in range(150):
        for v in vs.values():
            x16.train_doc(v, feats, tlog, seq, P, n, starts)
    for a, v in vs.items():
        assert v.bad == 0, a
        first, last = np.mean(v.run[:5]), np.mean(v.run[-5:])
        assert last < 0.5 * first, (a, first, last)
        print(f"{a}: loss {first:.3f} -> {last:.3f}", flush=True)
    assert torch.equal(vs["full"].W.detach()[:12], W0[:12]), "published rows moved"
    assert not torch.equal(vs["full"].W.detach()[12:], W0[12:]), "new rows did not train"
    assert not torch.equal(vs["full"].head.fc.weight, pub.fc.weight), "full body did not train"

    # epoch checkpoint: train_arms with 0 epochs left must restore the saved weights exactly
    with tempfile.TemporaryDirectory() as d:
        sd = {"epoch": x16.m.EPOCHS, **{k: {"W": v.W.detach(), "body": {nm: p for nm, p in v.head.state_dict().items()
                                                                       if not nm.startswith("lm_head")}}
                                        for k, v in vs.items()}}
        torch.save(sd, os.path.join(d, "heads_exp16.pt"))
        fresh = {a: x16.build_arm(a, head, cfg, "toy", model.get_input_embeddings(), ids) for a in x16.ARMS}
        x16.train_arms(None, model, fresh, {}, {}, d)
        for a in x16.ARMS:
            assert torch.equal(fresh[a].W, vs[a].W) and torch.equal(fresh[a].head.fc.weight, vs[a].head.fc.weight), a
            assert not fresh[a].head.training and not any(p.requires_grad for p in fresh[a].head.parameters())
    print("checkpoint resume exact; arms frozen for inference", flush=True)

    ids_p = torch.tensor([[1, 5, 7, 3, 9, 2]], device=D)
    stop = {19}
    ref = w.plain(model, ids_p, stop)
    for a, v in fresh.items():
        dr = x13.HeadDraft(v.head, v.W.detach(), v.ids)
        for thr in (0.0, 0.5):
            for fb in (False, True):
                resp, _ = x13.run(model, dr, ids_p, stop, thr, fb, "L")
                assert resp == ref, (a, thr, fb)
    # recover_ids: published rows locate themselves; one surplus new id is dropped when unambiguous
    hd, _ = toy_head()
    with torch.no_grad():
        hd.d2t.copy_(torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]))  # published target ids 0,1,3,4,6,7,...,16
    pub = (torch.arange(12) + hd.d2t.cpu())
    allid = torch.arange(20)
    newid = allid[~torch.isin(allid, pub)]  # 2, 5, 8, 11, 14, 17, 18, 19
    ids14 = torch.cat([pub, newid[[0, 2, 5]]]).sort().values
    pos = {int(t_): i for i, t_ in enumerate(pub.tolist())}
    W14 = torch.stack([hd.lm_head.weight[pos[int(t_)]].detach() if int(t_) in pos else torch.randn(cfg["hidden_size"], device=D)
                       for t_ in ids14])
    ids16 = torch.cat([ids14, newid[[3]]]).sort().values
    assert torch.equal(x16.recover_ids(ids16, W14, hd), ids14)
    ids16b = torch.cat([ids14, newid[[6]]]).sort().values  # 18 shares its gap (after 16) with 17: ambiguous
    assert x16.recover_ids(ids16b, W14, hd) is None
    print("recover_ids: exact when unambiguous, None otherwise", flush=True)
    assert x16.setting("full", "fx") == ("full", 0.0, False) and x16.setting("full", 0.4) == ("full", 0.4, True)
    print("test_exp16: arms train, rows frozen/free as specified, resume exact, identical to plain greedy -> OK")


if __name__ == "__main__":
    main()
