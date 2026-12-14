"""Tests for the in-context example prompts (synthetic data only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from memstudy import icl
from memstudy import prompt as P
from memstudy.conditions import NO_LIMIT, Condition, Context, NoMemory, get_condition
from memstudy.features import build_features
from memstudy.render import build_admissions
from memstudy.runner import Config
from memstudy.synth import make_dataset
from memstudy.tokens import TokenCounter

K = 4


@pytest.fixture(scope="module")
def built():
    t = make_dataset(n_pos=60, n_neg=60, seed=3)
    days = t["ms_days"]
    pool = days[days["scored"].astype(bool) & (days["day_index"] >= 2)]
    pool = pool[["hadm_id", "subject_id", "day_index", "y"]].sort_values(["hadm_id", "day_index"]).reset_index(drop=True)
    pool["group"] = pool["subject_id"].map(icl.patient_group)
    pool["y_adm"] = pool["hadm_id"].map(t["ms_sample_adm"].set_index("hadm_id")["y_adm"].astype(int))
    feats, sets = build_features(t["ms_events"], pool[["hadm_id", "subject_id", "day_index"]], t["ms_sample_adm"])
    feats = pool[["hadm_id", "day_index"]].merge(feats, on=["hadm_id", "day_index"], how="left")
    Z = icl.standardize_by_group(feats[sets["current"]], pool["group"].to_numpy())
    adm = build_admissions(t["ms_sample_adm"], t["ms_events"], t["ms_notes"], pool["hadm_id"].unique())
    targets = pool.iloc[::7].reset_index(drop=True)
    ctx = Context(TokenCounter(None))
    prompts, examples, knn = icl.build_prompts(targets, pool, Z, adm, ctx, K, example_tokens=120, seed=0)
    return dict(pool=pool, Z=Z, adm=adm, targets=targets, ctx=ctx, prompts=prompts, examples=examples, knn=knn)


def test_groups_are_fixed_and_by_patient():
    assert icl.patient_group(12345) == icl.patient_group(12345)
    g = [icl.patient_group(s) for s in range(2000)]
    assert set(g) == set(range(icl.N_GROUPS)) and min(np.bincount(g)) > 300


def test_audit_passes_and_counts(built):
    rep = icl.audit(built["prompts"], built["examples"], built["targets"], built["pool"], K)
    assert rep["targets"] == len(built["targets"])
    assert rep["example_rows"] == 2 * K * len(built["targets"])
    assert set(rep["example_cut_share_by_arm_and_outcome"]) == {"icl_similar_k4|y=0", "icl_similar_k4|y=1",
                                                                "icl_random_k4|y=0", "icl_random_k4|y=1"}


def test_no_example_from_the_targets_patient_or_group(built):
    ex = built["examples"].merge(built["targets"][["hadm_id", "day_index", "subject_id", "group"]],
                                 on=["hadm_id", "day_index"])
    assert (ex["ex_subject_id"] != ex["subject_id"]).all()
    assert (ex["ex_group"] != ex["group"]).all()
    assert (ex.groupby(["hadm_id", "day_index", "arm"])["ex_y"].sum() == K // 2).all()


def test_target_part_is_the_today_only_prompt(built):
    sim = built["prompts"]["icl_similar_k4"]
    for r in sim.itertuples():
        want = NoMemory().build(built["ctx"], built["adm"][r.hadm_id], r.day_index, NO_LIMIT, "both").user_text
        assert r.user_text.endswith(P.SEP + icl.TARGET_LABEL + P.SEP + want)
        assert r.user_text.rstrip().endswith(P.QUESTION)


def _outcomes(text):
    return [l[len(icl.OUTCOME_PREFIX):] for l in text.split("\n") if l.startswith(icl.OUTCOME_PREFIX)]


def test_arms_differ_only_as_designed(built):
    p = {c: d.set_index(["hadm_id", "day_index"])["user_text"] for c, d in built["prompts"].items()}
    assert set(p) == {"icl_similar_k4", "icl_flipped_k4", "icl_nolabel_k4", "icl_random_k4", "icl_randflip_k4"}
    for key in p["icl_similar_k4"].index:
        s, f, n = p["icl_similar_k4"][key], p["icl_flipped_k4"][key], p["icl_nolabel_k4"][key]
        r, rf = p["icl_random_k4"][key], p["icl_randflip_k4"][key]
        assert _outcomes(s) == ["No", "Yes", "Yes", "No"] == _outcomes(r)       # same slots for every target
        assert _outcomes(f) == ["Yes", "No", "No", "Yes"] == _outcomes(rf)
        assert _outcomes(n) == [] and "Known outcome" not in n
        assert [l for l in s.split("\n") if not l.startswith(icl.OUTCOME_PREFIX)][1:] == n.split("\n")[1:]
        assert [l for l in r.split("\n") if not l.startswith(icl.OUTCOME_PREFIX)] == \
               [l for l in rf.split("\n") if not l.startswith(icl.OUTCOME_PREFIX)]


def test_one_example_per_patient_and_slots_match_true_outcomes(built):
    ex = built["examples"].sort_values("position")
    g = ex.groupby(["hadm_id", "day_index", "arm"])
    assert (g["ex_subject_id"].nunique() == K).all()
    assert g["ex_y"].agg(list).map(lambda v: v == [0, 1, 1, 0]).all()


def test_scaling_never_uses_the_targets_group():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200), "const": 1.0})
    groups = np.arange(200) % 5
    Z0 = icl.standardize_by_group(X, groups)
    X2 = X.copy()
    X2.loc[groups == 0, "a"] = 1e6  # change only group 0's own values
    Z1 = icl.standardize_by_group(X2, groups)
    np.testing.assert_allclose(Z0[0][groups != 0], Z1[0][groups != 0])   # others unchanged under group 0's scaling
    assert Z0[0].shape[1] == 2                                            # constant column dropped


def test_examples_are_cut_to_the_token_budget(built):
    ctx = built["ctx"]
    for r in built["pool"].iloc[::25].itertuples():
        text, _ = icl.render_example(ctx, built["adm"][r.hadm_id], r.day_index, 1, 120)
        body = text.split("\n", 2)[2]
        assert ctx.count(body) <= 120 and body.count("=== Hospital day ") == 1


def test_similar_examples_are_nearer_than_random(built):
    ex = built["examples"]
    assert ex.loc[ex["arm"] == "icl_similar_k4", "distance"].mean() < ex.loc[ex["arm"] == "icl_random_k4", "distance"].mean()


def test_selection_is_deterministic_and_ignores_the_targets_outcome(built):
    pool, Z = built["pool"], built["Z"]
    a = icl.choose_examples(pool, Z, 10, K, seed=0)
    flipped = pool.copy()
    flipped.loc[10, "y"] = 1 - flipped.loc[10, "y"]
    b = icl.choose_examples(flipped, Z, 10, K, seed=0)
    assert a.similar == b.similar and a.random == b.random and a.knn_score == b.knn_score
    assert a.random != icl.choose_examples(pool, Z, 10, K, seed=1).random
    assert a.similar == icl.choose_examples(pool, Z, 10, K, seed=0).similar


def test_non_infected_examples_come_from_never_infected_admissions(built):
    ex, pool = built["examples"], built["pool"]
    adm = pool.groupby("hadm_id")["y_adm"].first()
    assert (ex.loc[ex["ex_y"] == 0, "ex_hadm_id"].map(adm) == 0).all()
    assert (ex.loc[ex["ex_y"] == 1, "ex_hadm_id"].map(adm) == 1).all()


def test_few_infected_patients_do_not_block_selection():
    pool = pd.DataFrame({"hadm_id": range(100, 112), "subject_id": [1, 1, 2, 2, 3, 3, 4, 5, 6, 7, 8, 9],
                         "day_index": 3, "y": [1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]})
    pool["group"] = [1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1]     # target is patient 3 (group 0)
    pool["y_adm"] = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    Z = {0: np.arange(12, dtype=float).reshape(-1, 1), 1: np.arange(12, dtype=float).reshape(-1, 1)}
    ch = icl.choose_examples(pool, Z, 4, K, seed=0)          # only two infected patients exist elsewhere
    assert sorted(pool.loc[ch.similar, "y"]) == [0, 0, 1, 1] and pool.loc[ch.similar, "subject_id"].nunique() == 4


def test_knn_scores_in_scores_format(built):
    knn = built["knn"]
    assert len(knn) == len(built["targets"]) and np.isfinite(knn["score"]).all()
    assert set(knn["condition"]) == {"icl_knn_k4"} and (knn["budget"] == NO_LIMIT).all()


@pytest.mark.parametrize("tamper", ["same_patient", "same_group", "unbalanced", "flip_extra", "nolabel_leak",
                                    "target_changed", "randflip_wrong", "duplicate_patient", "slot_order",
                                    "missing_arm_rows", "wrong_outcome_in_table", "random_scrambled", "extra_row",
                                    "neg_from_infected_admission"])
def test_audit_catches_violations(built, tamper):
    prompts = {c: d.copy() for c, d in built["prompts"].items()}
    ex, targets, pool = built["examples"].copy(), built["targets"], built["pool"]
    if tamper == "same_patient":
        subj = targets.set_index(["hadm_id", "day_index"])["subject_id"]
        ex.loc[0, "ex_subject_id"] = subj[(ex.loc[0, "hadm_id"], ex.loc[0, "day_index"])]
    elif tamper == "same_group":
        ex.loc[0, "ex_group"] = (ex.loc[0, "ex_group"] + 1) % icl.N_GROUPS
    elif tamper == "unbalanced":
        ex.loc[0, "ex_y"] = 1 - ex.loc[0, "ex_y"]
    elif tamper == "flip_extra":
        prompts["icl_flipped_k4"].loc[0, "user_text"] = prompts["icl_flipped_k4"].loc[0, "user_text"].replace("Patient:", "Patient :", 1)
    elif tamper == "nolabel_leak":
        prompts["icl_nolabel_k4"].loc[0, "user_text"] = prompts["icl_similar_k4"].loc[0, "user_text"]
    elif tamper == "target_changed":
        prompts["icl_random_k4"].loc[0, "user_text"] += " "
        prompts["icl_randflip_k4"].loc[0, "user_text"] += " "
    elif tamper == "randflip_wrong":
        prompts["icl_randflip_k4"].loc[0, "user_text"] = prompts["icl_random_k4"].loc[0, "user_text"]
    elif tamper == "duplicate_patient":
        first = ex[(ex["arm"] == "icl_similar_k4")].index[:2]
        ex.loc[first[1], ["ex_subject_id", "ex_group"]] = ex.loc[first[0], ["ex_subject_id", "ex_group"]].to_numpy()
    elif tamper == "missing_arm_rows":
        ex = ex[ex["arm"] != "icl_random_k4"]
    elif tamper == "wrong_outcome_in_table":
        ex.loc[ex.index[0], "ex_subject_id"] = -1
    elif tamper == "random_scrambled":      # random and randflip both carry the flipped order
        prompts["icl_random_k4"].loc[0, "user_text"] = icl._swap_outcomes(prompts["icl_random_k4"].loc[0, "user_text"])
        prompts["icl_randflip_k4"].loc[0, "user_text"] = icl._swap_outcomes(prompts["icl_randflip_k4"].loc[0, "user_text"])
    elif tamper == "extra_row":
        prompts["icl_flipped_k4"] = pd.concat([prompts["icl_flipped_k4"], prompts["icl_flipped_k4"].iloc[[0]].assign(day_index=999)])
    elif tamper == "neg_from_infected_admission":
        pool = pool.copy()
        h = ex.loc[ex["ex_y"] == 0, "ex_hadm_id"].iloc[0]
        pool.loc[pool["hadm_id"] == h, "y_adm"] = 1
    elif tamper == "slot_order":
        first = ex[(ex["arm"] == "icl_random_k4")].index[:2]
        ex.loc[first, "position"] = ex.loc[first, "position"].to_numpy()[::-1]
    with pytest.raises(AssertionError):
        icl.audit(prompts, ex, targets, pool, K)


def test_audit_compares_with_saved_today_only_prompts(built):
    saved = {}
    for r in built["targets"].itertuples():
        saved[(r.hadm_id, r.day_index)] = NoMemory().build(built["ctx"], built["adm"][r.hadm_id], r.day_index, NO_LIMIT, "both").user_text
    rep = icl.audit(built["prompts"], built["examples"], built["targets"], built["pool"], K, saved)
    assert rep["target_part_equals_saved_prompt"] == len(built["targets"])
    key = next(iter(saved))
    saved[key] += "x"
    with pytest.raises(AssertionError):
        icl.audit(built["prompts"], built["examples"], built["targets"], built["pool"], K, saved)


def test_runner_accepts_the_prebuilt_names():
    for name in ("icl_similar_k4", "icl_flipped_k4", "icl_nolabel_k4", "icl_random_k4", "icl_randflip_k4"):
        cfg = Config.parse(f"{name}:both:-1")
        assert cfg.slug == f"{name}__both__nolimit"
        with pytest.raises(RuntimeError):
            get_condition(name).build(None, None, 1, -1, "both")


# ---------------------------------------------------------------- memory mode (Dec 14, 2026)

MEM_BUDGET = 4000
MEM_ARMS = {"iclm_similar_k4", "iclm_flipped_k4", "iclm_nolabel_k4", "iclm_random_k4", "iclm_randflip_k4"}


class FakeMemory(Condition):
    """Stands in for a saved-memory condition: three facts that name their own admission."""

    name = "fake_memory"
    trim_from_end = True

    def memory(self, ctx, adm, n, variant, room):
        if n <= 1:
            return [], None, False, 0
        chosen = []
        for i in range(3):
            item = f"- fact {i} of admission {adm.hadm_id} before day {n}"
            cost = ctx.count(item) + 1
            if cost > room:
                break
            chosen.append(item)
            room -= cost
        return chosen, (P.SAVED_MEMORY_LABEL if chosen else None), len(chosen) < 3, len(chosen)


@pytest.fixture(scope="module")
def mem(built):
    memory = FakeMemory()
    prompts, examples, knn = icl.build_prompts(built["targets"], built["pool"], built["Z"], built["adm"], built["ctx"],
                                               K, seed=0, memory=memory, memory_budget=MEM_BUDGET, prefix="iclm")
    saved = {(int(r.hadm_id), int(r.day_index)):
             memory.build(built["ctx"], built["adm"][r.hadm_id], r.day_index, MEM_BUDGET, "both").user_text
             for r in built["pool"].itertuples()}
    return dict(memory=memory, prompts=prompts, examples=examples, knn=knn, saved=saved)


def test_memory_mode_passes_the_audit_and_is_rebuilt_from_saved_prompts(built, mem):
    rep = icl.audit(mem["prompts"], mem["examples"], built["targets"], built["pool"], K, mem["saved"],
                    prefix="iclm", saved_cases=mem["saved"])
    n = len(built["targets"])
    assert set(mem["prompts"]) == MEM_ARMS and set(mem["knn"]["condition"]) == {"iclm_knn_k4"}
    assert rep["target_part_equals_saved_prompt"] == n and rep["prompts_rebuilt_from_saved_memory_prompts"] == 2 * n
    assert min(rep["example_share_with_memory_by_arm_and_outcome"].values()) > 0.5
    keys = {f"{a}|y={y}" for a in ("iclm_similar_k4", "iclm_random_k4") for y in (0, 1)}
    for name in ("distinct_example_days_by_arm_and_outcome", "max_example_reuse_share_by_arm_and_outcome",
                 "top5_example_slot_share_by_arm_and_outcome", "example_today_cut_share_by_arm_and_outcome"):
        assert set(rep[name]) == keys
    ex = mem["examples"]
    g = ex[(ex["arm"] == "iclm_similar_k4") & (ex["ex_y"] == 1)].groupby(["ex_hadm_id", "ex_day_index"]).size()
    assert rep["distinct_example_days_by_arm_and_outcome"]["iclm_similar_k4|y=1"] == len(g)
    assert rep["max_example_reuse_share_by_arm_and_outcome"]["iclm_similar_k4|y=1"] == pytest.approx(g.max() / n)
    assert rep["top5_example_slot_share_by_arm_and_outcome"]["iclm_similar_k4|y=1"] == pytest.approx(g.nlargest(5).sum() / g.sum())
    assert not (ex["today_cut"] & ~ex["cut"]).any()          # a cut day block always sets the cut flag
    big = icl.build_prompts(built["targets"].iloc[:5], built["pool"], built["Z"], built["adm"], built["ctx"], K, seed=0,
                            memory=mem["memory"], memory_budget=10 ** 6, prefix="iclm")[1]
    assert not big["today_cut"].any() and not big["cut"].any()


def test_today_block_cut_flags_a_record_that_lost_notes(built):
    ctx = built["ctx"]
    adm, n = next((a, d) for a in built["adm"].values() for d, blk in sorted(a.blocks.items())
                  if d >= 2 and blk.notes and ctx.count(blk.render("both")) > 300)
    full = FakeMemory().build(ctx, adm, n, 10 ** 6, "both")
    tight = FakeMemory().build(ctx, adm, n, 300, "both")
    assert not icl.today_block_cut(adm, n, full.user_text) and not full.truncated
    assert icl.today_block_cut(adm, n, tight.user_text) and tight.truncated


def test_memory_mode_picks_the_same_examples_as_today_only_mode(built, mem):
    cols = ["hadm_id", "day_index", "position", "ex_hadm_id", "ex_day_index", "ex_y", "distance"]
    a = built["examples"].assign(arm=lambda d: d["arm"].str.replace("icl_", "", 1))
    b = mem["examples"].assign(arm=lambda d: d["arm"].str.replace("iclm_", "", 1))
    pd.testing.assert_frame_equal(a[cols + ["arm"]].reset_index(drop=True), b[cols + ["arm"]].reset_index(drop=True))


def test_memory_mode_target_and_cases_carry_their_own_memory_only(built, mem):
    sim = mem["prompts"]["iclm_similar_k4"].set_index(["hadm_id", "day_index"])["user_text"]
    ex = mem["examples"][mem["examples"]["arm"] == "iclm_similar_k4"].sort_values("position")
    with_memory = 0
    for (h, d), g in ex.groupby(["hadm_id", "day_index"]):
        text = sim[(h, d)]
        head, tail = text.split(P.SEP + icl.TARGET_LABEL + P.SEP)
        assert tail == mem["saved"][(h, d)] and tail.endswith(P.QUESTION)
        assert f"of admission {h} " not in head and P.QUESTION not in head
        assert head.count(P.today_label(0).split("(")[0]) == K          # one "Most recent day" per case
        shown = {int(l.split("of admission ")[1].split(" ")[0]) for l in head.split("\n") if l.startswith("- fact")}
        assert shown <= set(g["ex_hadm_id"].astype(int))                 # memory lines only of the shown patients
        with_memory += bool(shown)
    assert with_memory > 0


def test_memory_mode_flipped_differs_only_in_the_outcome_words(mem):
    s = mem["prompts"]["iclm_similar_k4"].set_index(["hadm_id", "day_index"])["user_text"]
    f = mem["prompts"]["iclm_flipped_k4"].set_index(["hadm_id", "day_index"])["user_text"]
    for key in s.index:
        assert f[key] == icl._swap_outcomes(s[key]) and f[key] != s[key]
        assert _outcomes(s[key]) == ["No", "Yes", "Yes", "No"] and _outcomes(f[key]) == ["Yes", "No", "No", "Yes"]


@pytest.mark.parametrize("tamper", ["case_text", "saved_case", "target_text", "missing_saved"])
def test_memory_mode_audit_catches_violations(built, mem, tamper):
    prompts = {c: d.copy() for c, d in mem["prompts"].items()}
    saved = dict(mem["saved"])
    ex = mem["examples"]
    key = (int(ex.iloc[0]["ex_hadm_id"]), int(ex.iloc[0]["ex_day_index"]))
    if tamper == "case_text":            # the same edit in every arm keeps the arms consistent with each other
        for c in prompts:
            prompts[c].loc[0, "user_text"] = prompts[c].loc[0, "user_text"].replace("Reference case 1\n", "Reference case 1\n ", 1)
    elif tamper == "saved_case":
        saved[key] = " " + saved[key]
    elif tamper == "target_text":
        t = (int(built["targets"].iloc[0]["hadm_id"]), int(built["targets"].iloc[0]["day_index"]))
        saved[t] = saved[t].replace("Patient", "Patient ", 1)
    elif tamper == "missing_saved":
        del saved[key]
    with pytest.raises(AssertionError):
        icl.audit(prompts, ex, built["targets"], built["pool"], K, mem["saved"] if tamper != "target_text" else saved,
                  prefix="iclm", saved_cases=saved)


def test_memory_mode_needs_its_own_prefix_and_a_budget(built):
    args = (built["targets"], built["pool"], built["Z"], built["adm"], built["ctx"], K)
    with pytest.raises(ValueError):
        icl.build_prompts(*args, memory=FakeMemory(), memory_budget=MEM_BUDGET)
    with pytest.raises(ValueError):
        icl.build_prompts(*args, memory=FakeMemory(), prefix="iclm")


def test_runner_accepts_the_memory_mode_names():
    for name in sorted(MEM_ARMS):
        assert Config.parse(f"{name}:both:-1").slug == f"{name}__both__nolimit"
        with pytest.raises(RuntimeError):
            get_condition(name).build(None, None, 1, -1, "both")
