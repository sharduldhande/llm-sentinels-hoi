"""In-context examples from other patients (design of Dec 12, 2026).

Each prompt shows ``k`` solved day records of other patients, then the target day exactly as the
today-only prompt shows it. Prompts are built once on a CPU machine and saved under
``<out>/prompts/<condition>__both__nolimit/``; GPU jobs score them with ``runner --from-prompts``.

Arms (all on the same target rows):

* ``icl_similar_k4``  nearest infected and nearest non-infected days, true outcomes
* ``icl_flipped_k4``  the same examples, every outcome swapped
* ``icl_nolabel_k4``  the same examples, no outcome lines
* ``icl_random_k4``   examples drawn at random, true outcomes
* ``icl_randflip_k4`` the same random examples, every outcome swapped
* ``icl_knn_k4``      no LLM: distance to the nearest non-infected minus nearest infected examples

Rules that keep outcomes from leaking: patients are put in groups by a fixed hash of
``subject_id`` and a target only gets examples from other groups, at most one per patient; an
example is one scored primary day and shows only that day's block; similarity uses features
only, never the outcome, and is scaled with statistics of the other groups.

The true outcomes sit in the same slot order in every prompt (``slot_labels``), so the answer of
the last example is a constant within an arm and cannot add target-to-target noise.

Memory mode (design of Dec 14, 2026; ``--memory mem0 --memory-budget 1000 --prefix iclm``): the
target part is the saved-memory prompt of the target day (its own Mem0 memory plus today), and
every reference case is the saved-memory prompt of the other patient's day at the same budget
with the question removed (that patient's own memory plus that day). The pool is then limited to
days whose memory was written, so targets and examples carry the same kind of record. Arm names
get the prefix (``iclm_similar_k4`` ...), and the reference for every contrast is the memory
prompt alone.

Data rule: stdout gets aggregates only. Prompts and the example table go only to the output store.
"""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import prompt as P
from .conditions import NO_LIMIT, Condition, Context, NoMemory, fit_today
from .render import Admission

SALT = "epi-icl-v1"
N_GROUPS = 5
VARIANT = "both"
SIMILAR, FLIPPED, NOLABEL, RANDOM, RANDFLIP, KNN = (
    "icl_similar_k{k}", "icl_flipped_k{k}", "icl_nolabel_k{k}", "icl_random_k{k}", "icl_randflip_k{k}",
    "icl_knn_k{k}")
LLM_ARMS = (SIMILAR, FLIPPED, NOLABEL, RANDOM, RANDFLIP)
INTRO_LABELED = ("Reference cases: day records of other hospitalized patients, each followed by "
                 "that patient's known outcome. The patient to assess comes after them.")
INTRO_UNLABELED = ("Reference cases: day records of other hospitalized patients. The patient to "
                   "assess comes after them.")
OUTCOME_PREFIX = "Known outcome, first new hospital-onset infection in the next 24 hours: "
TARGET_LABEL = "Patient to assess:"
PREFIX = "icl"


def arm_name(arm: str, k: int, prefix: str = PREFIX) -> str:
    """Name of an arm, e.g. ``icl_similar_k4``; memory mode uses another prefix (``iclm``)."""
    name = arm.format(k=k)
    if not name.startswith(PREFIX + "_"):
        raise ValueError(f"unexpected arm name {name!r}")
    return prefix + name[len(PREFIX):]


def patient_group(subject_id: int, n_groups: int = N_GROUPS, salt: str = SALT) -> int:
    """Group of a patient: a fixed hash, so it never depends on row order or on the outcome."""
    h = hashlib.sha256(f"{salt}:{int(subject_id)}".encode()).hexdigest()
    return int(h[:12], 16) % n_groups


def outcome_line(y: int) -> str:
    return OUTCOME_PREFIX + ("Yes" if int(y) == 1 else "No")


def slot_labels(k: int) -> list[int]:
    """True outcome shown in each example slot, the same for every target (1 = infected)."""
    if k % 2 or k < 2:
        raise ValueError("k must be even")
    return [0, 1, 1, 0] if k == 4 else [i % 2 for i in range(k)]


def standardize_by_group(X: pd.DataFrame, groups: np.ndarray) -> dict[int, np.ndarray]:
    """For each patient group ``g``: z-scores of every row, with medians, means and SDs taken
    only from rows of the other groups (missing values at the median; constant columns dropped)."""
    A = X.to_numpy(float)
    A = np.where(np.isfinite(A), A, np.nan)
    out = {}
    for g in np.unique(groups):
        fit = A[groups != g]
        med = np.nanmedian(fit, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        F = np.where(np.isnan(fit), med, fit)
        mean, sd = F.mean(axis=0), F.std(axis=0)
        keep = sd > 0
        B = np.where(np.isnan(A), med, A)
        out[int(g)] = (B[:, keep] - mean[keep]) / sd[keep]
    return out


@dataclass
class Choice:
    """Examples chosen for one target: pool row positions, in display (slot) order."""
    similar: list[int]
    random: list[int]
    knn_score: float
    dist: dict[int, float]


def _into_slots(pos: list[int], neg: list[int], slots: list[int], rng) -> list[int]:
    pos = [pos[i] for i in rng.permutation(len(pos))]
    neg = [neg[i] for i in rng.permutation(len(neg))]
    return [pos.pop() if s == 1 else neg.pop() for s in slots]


def choose_examples(pool: pd.DataFrame, Zs: dict[int, np.ndarray], target_pos: int, k: int = 4,
                    seed: int = 0) -> Choice:
    """Pick ``k/2`` infected and ``k/2`` non-infected pool rows for the target at ``target_pos``.

    ``pool`` has columns hadm_id, subject_id, day_index, y, group and optionally y_adm; ``Zs[g]`` is
    the feature matrix scaled without group ``g``. Candidates are rows of other patient groups; no
    two examples of one prompt come from the same patient. With ``y_adm`` present, non-infected
    examples come only from admissions that never get the infection (in the sample, 4 in 10 scored
    non-infection days are earlier days of admissions that do; in the cohort such days are rare).
    """
    half, slots = k // 2, slot_labels(k)
    t = pool.iloc[target_pos]
    Z = Zs[int(t["group"])]
    cand = np.flatnonzero((pool["group"].to_numpy() != t["group"]))
    y = pool["y"].to_numpy(int)
    subj = pool["subject_id"].to_numpy()
    d = np.sqrt(((Z[cand] - Z[target_pos]) ** 2).sum(axis=1))
    ok_neg = (y == 0) & (pool["y_adm"].to_numpy(int) == 0) if "y_adm" in pool.columns else (y == 0)

    def pick(seq):
        """First ``half`` infected rows of ``seq``, then first ``half`` eligible non-infected rows,
        never two rows of one patient. Infected rows go first so the smaller class is never blocked."""
        chosen_pos, chosen_neg, used = [], [], set()
        for c in seq:
            if y[c] == 1 and len(chosen_pos) < half and subj[c] not in used:
                chosen_pos.append(int(c)); used.add(subj[c])
        for c in seq:
            if ok_neg[c] and len(chosen_neg) < half and subj[c] not in used:
                chosen_neg.append(int(c)); used.add(subj[c])
        if len(chosen_pos) < half or len(chosen_neg) < half:
            raise RuntimeError("not enough candidate examples in the other groups")
        return chosen_pos, chosen_neg

    order = np.argsort(d, kind="mergesort")
    pos, neg = pick(cand[order])
    dist = {int(cand[i]): float(d[i]) for i in range(len(cand))}
    knn = float(np.mean([dist[i] for i in neg]) - np.mean([dist[i] for i in pos]))
    key = [seed, int(t["hadm_id"]), int(t["day_index"])]
    sim = _into_slots(pos, neg, slots, np.random.default_rng(key + [1]))
    rng = np.random.default_rng(key + [2])
    rpos, rneg = pick(rng.permutation(cand))
    rnd = _into_slots(rpos, rneg, slots, rng)
    return Choice(sim, rnd, knn, dist)


def render_example(ctx: Context, adm: Admission, day_index: int, number: int, tokens: int) -> tuple[str, bool]:
    """One reference case without its outcome line: header and that day's block, cut to ``tokens``."""
    text, cut = fit_today(ctx, adm, day_index, VARIANT, tokens)
    return f"Reference case {number}\n{adm.header}\n{text}", cut


def render_memory_example(ctx: Context, memory: Condition, adm: Admission, day_index: int, number: int,
                          budget: int) -> tuple[str, bool, int, bool]:
    """One reference case in memory mode, without its outcome line: the other patient's saved-memory
    prompt for that day at ``budget`` (header, memory items, that day's block) minus the question.
    Returns (text, truncated, number of memory items shown, today's block cut)."""
    b = memory.build(ctx, adm, day_index, budget, VARIANT)
    tail = P.SEP + P.QUESTION
    if not b.user_text.endswith(tail) or b.user_text.count(P.QUESTION) != 1:
        raise RuntimeError("a memory prompt does not end with exactly one question")
    return (f"Reference case {number}\n{b.user_text[:-len(tail)]}", bool(b.truncated), int(b.n_days_shown),
            today_block_cut(adm, day_index, b.user_text))


def today_block_cut(adm: Admission, day_index: int, user_text: str) -> bool:
    """True when the prompt does not hold the day's block in full (notes dropped to fit the budget)."""
    return adm.block(day_index).render(VARIANT) not in user_text


def assemble(cases: list[str], outcomes: list[int] | None, target_text: str) -> str:
    """Examples first, then the target part. ``outcomes=None`` leaves the outcome lines out."""
    parts = [INTRO_UNLABELED if outcomes is None else INTRO_LABELED]
    for i, case in enumerate(cases):
        parts.append(case if outcomes is None else f"{case}\n{outcome_line(outcomes[i])}")
    parts += [TARGET_LABEL, target_text]
    return P.SEP.join(parts)


def build_prompts(targets: pd.DataFrame, pool: pd.DataFrame, Zs: dict[int, np.ndarray],
                  admissions: dict[int, Admission], ctx: Context, k: int = 4, example_tokens: int = 3000,
                  seed: int = 0, memory: Condition | None = None, memory_budget: int | None = None,
                  prefix: str = PREFIX
                  ) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """Prompts per arm, the example table and the kNN scores for ``targets``.

    ``targets`` rows must be rows of ``pool`` (matched on hadm_id, day_index). With ``memory`` (a
    saved-memory condition) and ``memory_budget``, the target part and every reference case are
    that condition's prompts at that budget instead of today-only records.
    """
    if k % 2:
        raise ValueError("k must be even")
    if (memory is None) != (memory_budget is None):
        raise ValueError("memory and memory_budget go together")
    if memory is not None and prefix == PREFIX:
        raise ValueError("memory mode needs its own arm prefix")
    names = {a: arm_name(a, k, prefix) for a in LLM_ARMS + (KNN,)}
    pos_of = {(int(h), int(d)): i for i, (h, d) in enumerate(zip(pool["hadm_id"], pool["day_index"]))}
    no_memory = NoMemory()
    rows = {names[a]: [] for a in LLM_ARMS}
    ex_rows, knn_rows = [], []
    overhead = ctx.count(P.SYSTEM) + P.TEMPLATE_OVERHEAD_TOKENS
    for h, d in zip(targets["hadm_id"], targets["day_index"]):
        h, d = int(h), int(d)
        ch = choose_examples(pool, Zs, pos_of[(h, d)], k, seed)
        if memory is None:
            tb = no_memory.build(ctx, admissions[h], d, NO_LIMIT, VARIANT)
        else:
            tb = memory.build(ctx, admissions[h], d, memory_budget, VARIANT)

        def cases(idx):
            out, cuts, items, tcuts = [], [], [], []
            for j, i in enumerate(idx):
                r = pool.iloc[i]
                ex_adm, ex_day = admissions[int(r["hadm_id"])], int(r["day_index"])
                if memory is None:
                    text, c = render_example(ctx, ex_adm, ex_day, j + 1, example_tokens)
                    n_items, tc = 0, bool(c)
                else:
                    text, c, n_items, tc = render_memory_example(ctx, memory, ex_adm, ex_day, j + 1, memory_budget)
                out.append(text)
                cuts.append(bool(c))
                items.append(n_items)
                tcuts.append(bool(tc))
            return out, [int(pool.iloc[i]["y"]) for i in idx], cuts, items, tcuts

        sim_cases, sim_y, sim_cuts, sim_items, sim_tc = cases(ch.similar)
        rnd_cases, rnd_y, rnd_cuts, rnd_items, rnd_tc = cases(ch.random)
        sim_cut, rnd_cut = any(sim_cuts), any(rnd_cuts)
        texts = {
            names[SIMILAR]: (assemble(sim_cases, sim_y, tb.user_text), sim_cut),
            names[FLIPPED]: (assemble(sim_cases, [1 - v for v in sim_y], tb.user_text), sim_cut),
            names[NOLABEL]: (assemble(sim_cases, None, tb.user_text), sim_cut),
            names[RANDOM]: (assemble(rnd_cases, rnd_y, tb.user_text), rnd_cut),
            names[RANDFLIP]: (assemble(rnd_cases, [1 - v for v in rnd_y], tb.user_text), rnd_cut),
        }
        for cond, (text, cut) in texts.items():
            rows[cond].append({"hadm_id": h, "day_index": d, "condition": cond, "variant": VARIANT,
                               "budget": NO_LIMIT, "user_text": text,
                               "prompt_tokens": ctx.count(text) + overhead,
                               "truncated": bool(cut or tb.truncated), "n_days_shown": k,
                               "prompt_version": P.PROMPT_VERSION})
        for arm, idx, cuts, cs, its, tcs in ((names[SIMILAR], ch.similar, sim_cuts, sim_cases, sim_items, sim_tc),
                                             (names[RANDOM], ch.random, rnd_cuts, rnd_cases, rnd_items, rnd_tc)):
            for j, i in enumerate(idx):
                r = pool.iloc[i]
                ex_rows.append({"hadm_id": h, "day_index": d, "arm": arm, "position": j + 1,
                                "ex_hadm_id": int(r["hadm_id"]), "ex_subject_id": int(r["subject_id"]),
                                "ex_day_index": int(r["day_index"]), "ex_y": int(r["y"]),
                                "ex_group": int(r["group"]), "distance": ch.dist[i], "cut": cuts[j],
                                "tokens": ctx.count(cs[j]), "memory_items": its[j], "today_cut": tcs[j]})
        knn_rows.append({"hadm_id": h, "day_index": d, "condition": names[KNN], "variant": VARIANT,
                         "budget": NO_LIMIT, "score": ch.knn_score, "lp_yes": float("nan"),
                         "lp_no": float("nan"), "forced": 0, "prompt_tokens": 0, "model_tokens": 0,
                         "reasoning_tokens": 0, "reasoning_capped": 0, "truncated": False, "n_days_shown": k})
    return ({c: pd.DataFrame(v) for c, v in rows.items()}, pd.DataFrame(ex_rows), pd.DataFrame(knn_rows))


def _swap_outcomes(text: str) -> str:
    yes, no = OUTCOME_PREFIX + "Yes", OUTCOME_PREFIX + "No"
    return text.replace(yes, "\0").replace(no, yes).replace("\0", no)


def audit(prompts: dict[str, pd.DataFrame], examples: pd.DataFrame, targets: pd.DataFrame, pool: pd.DataFrame,
          k: int = 4, saved_target: dict[tuple[int, int], str] | None = None, prefix: str = PREFIX,
          saved_cases: dict[tuple[int, int], str] | None = None) -> dict:
    """Mechanical leak and layout checks. Raises on any violation; returns aggregate counts.

    ``saved_target`` holds the earlier saved prompt of each target row (today-only, or the memory
    prompt in memory mode); the target part of every prompt must equal it exactly.

    ``saved_cases`` (memory mode) holds earlier saved memory prompts by (hadm_id, day_index). Every
    similar and random prompt is then rebuilt from the example table and those saved prompts alone
    and must equal the built prompt, so the text of each reference case is tied to its table row."""
    names = {a: arm_name(a, k, prefix) for a in LLM_ARMS}
    slots = slot_labels(k)
    tgt = targets.set_index(["hadm_id", "day_index"])
    pool_keys = set(zip(pool["hadm_id"].astype(int), pool["day_index"].astype(int)))
    group_of = {int(s): patient_group(int(s)) for s in pd.concat([pool["subject_id"], targets["subject_id"]]).unique()}
    if len(examples) != 2 * k * len(tgt) or set(examples["arm"]) != {names[SIMILAR], names[RANDOM]}:
        raise AssertionError("the example table does not hold k rows per target for the similar and random arms")
    truth = pool[["hadm_id", "day_index", "subject_id", "y"]].rename(
        columns={"hadm_id": "ex_hadm_id", "day_index": "ex_day_index", "subject_id": "p_subject", "y": "p_y"})
    chk = examples.merge(truth, on=["ex_hadm_id", "ex_day_index"], how="left")
    if chk["p_y"].isna().any() or (chk["p_subject"] != chk["ex_subject_id"]).any() or (chk["p_y"] != chk["ex_y"]).any():
        raise AssertionError("an example's patient or outcome does not match the pool")
    if "y_adm" in pool.columns:
        adm_pos = pool.groupby("hadm_id")["y_adm"].first()
        if (examples.loc[examples["ex_y"] == 0, "ex_hadm_id"].map(adm_pos) != 0).any():
            raise AssertionError("a non-infected example comes from an admission that gets the infection")
    ex = examples.merge(tgt[["subject_id"]].reset_index(), on=["hadm_id", "day_index"], how="left")
    if ex["subject_id"].isna().any():
        raise AssertionError("an example row has no target")
    if (ex["ex_subject_id"] == ex["subject_id"]).any():
        raise AssertionError("an example comes from the target's own patient")
    if (ex["ex_group"] == ex["subject_id"].map(group_of)).any():
        raise AssertionError("an example comes from the target's own patient group")
    if (ex["ex_group"] != ex["ex_subject_id"].map(group_of)).any():
        raise AssertionError("an example's stored group does not match its patient")
    if not all((int(h), int(d)) in pool_keys for h, d in zip(ex["ex_hadm_id"], ex["ex_day_index"])):
        raise AssertionError("an example is not a pool row (scored primary day)")
    per = ex.sort_values("position").groupby(["hadm_id", "day_index", "arm"])
    if not (per["ex_y"].agg(list).map(lambda v: v == slots)).all():
        raise AssertionError("a prompt's true outcomes are not in the fixed slot order")
    if not (per["ex_subject_id"].nunique() == k).all():
        raise AssertionError("two examples of one prompt come from the same patient")
    text = {a: prompts[names[a]].set_index(["hadm_id", "day_index"])["user_text"] for a in LLM_ARMS}
    n_lines = {SIMILAR: k, FLIPPED: k, NOLABEL: 0, RANDOM: k, RANDFLIP: k}
    sep_target = P.SEP + TARGET_LABEL + P.SEP
    saved_equal = 0
    for key in text[SIMILAR].index:
        s, f, n, r, rf = (text[a][key] for a in LLM_ARMS)
        for a in LLM_ARMS:
            if text[a][key].count(OUTCOME_PREFIX) != n_lines[a]:
                raise AssertionError(f"{names[a]}: wrong number of outcome lines")
            if text[a][key].count("Reference case ") < k:
                raise AssertionError(f"{names[a]}: fewer than k reference cases")
            if text[a][key].count(P.QUESTION) != 1 or not text[a][key].endswith(P.QUESTION):
                raise AssertionError(f"{names[a]}: the question does not appear exactly once, at the end")
        want = ["Yes" if v else "No" for v in slots]
        for name, txt in ((names[SIMILAR], s), (names[RANDOM], r)):
            if [l[len(OUTCOME_PREFIX):] for l in txt.split("\n") if l.startswith(OUTCOME_PREFIX)] != want:
                raise AssertionError(f"{name}: outcome lines are not the fixed slot order")
        if not all(x.startswith(INTRO_LABELED + P.SEP) for x in (s, f, r, rf)) or not n.startswith(INTRO_UNLABELED + P.SEP):
            raise AssertionError("a prompt does not start with the expected introduction")
        if f != _swap_outcomes(s) or rf != _swap_outcomes(r):
            raise AssertionError("a flipped arm differs from its source by more than the outcome words")
        stripped = "\n".join(l for l in s.split("\n") if not l.startswith(OUTCOME_PREFIX))
        if n != stripped.replace(INTRO_LABELED, INTRO_UNLABELED, 1):
            raise AssertionError("nolabel differs from similar by more than the outcome lines")
        tail = s.split(sep_target, 1)
        if len(tail) != 2 or not all(t.endswith(sep_target + tail[1]) for t in (f, n, r, rf)):
            raise AssertionError("the target part is not identical across arms")
        if tail[1].count("=== Hospital day ") != 1:
            raise AssertionError("the target part shows more than one day block")
        if tail[0].count("=== Hospital day ") != k or r.split(sep_target, 1)[0].count("=== Hospital day ") != k:
            raise AssertionError("the examples show more or fewer than k day blocks")
        if saved_target is not None:
            if saved_target.get((int(key[0]), int(key[1]))) != tail[1]:
                raise AssertionError("the target part differs from the saved prompt of that row")
            saved_equal += 1
    rebuilt = 0
    if saved_cases is not None:
        q = P.SEP + P.QUESTION
        ordered = ex.sort_values("position")
        for arm in (SIMILAR, RANDOM):
            for (h, d), g in ordered[ordered["arm"] == names[arm]].groupby(["hadm_id", "day_index"]):
                keys = [(int(a), int(b)) for a, b in zip(g["ex_hadm_id"], g["ex_day_index"])]
                src = [saved_cases.get(key) for key in keys + [(int(h), int(d))]]
                if any(v is None or not v.endswith(q) for v in src):
                    raise AssertionError("a reference case or target has no saved memory prompt to check against")
                cases = [f"Reference case {j + 1}\n{v[:-len(q)]}" for j, v in enumerate(src[:-1])]
                if assemble(cases, [int(v) for v in g["ex_y"]], src[-1]) != text[arm][(h, d)]:
                    raise AssertionError(f"{names[arm]}: a prompt is not its table rows' saved memory prompts")
                rebuilt += 1
    for a in LLM_ARMS:
        if set(text[a].index) != set(tgt.index) or len(text[a]) != len(tgt):
            raise AssertionError(f"{names[a]}: prompts and targets do not cover the same rows")
    rep = {"targets": int(len(tgt)), "example_rows": int(len(ex)),
           "distinct_example_days": int(ex[["ex_hadm_id", "ex_day_index"]].drop_duplicates().shape[0]),
           "target_part_equals_saved_prompt": int(saved_equal),
           "prompts_rebuilt_from_saved_memory_prompts": int(rebuilt),
           "tokens_mean": {c: float(p["prompt_tokens"].mean()) for c, p in prompts.items()},
           "tokens_max": {c: int(p["prompt_tokens"].max()) for c, p in prompts.items()},
           "share_truncated": {c: float(p["truncated"].mean()) for c, p in prompts.items()}}
    if "cut" in ex.columns:
        g = ex.groupby(["arm", "ex_y"])
        rep["example_cut_share_by_arm_and_outcome"] = {f"{a}|y={y}": float(v) for (a, y), v in g["cut"].mean().items()}
        rep["example_tokens_mean_by_arm_and_outcome"] = {f"{a}|y={y}": float(v) for (a, y), v in g["tokens"].mean().items()}
    reuse = ex.groupby(["arm", "ex_y", "ex_hadm_id", "ex_day_index"]).size()
    by = reuse.groupby(level=["arm", "ex_y"])
    rep["distinct_example_days_by_arm_and_outcome"] = {f"{a}|y={y}": int(v) for (a, y), v in by.size().items()}
    rep["max_example_reuse_share_by_arm_and_outcome"] = {     # share of targets that show the most reused day
        f"{a}|y={y}": float(v / len(tgt)) for (a, y), v in by.max().items()}
    rep["top5_example_slot_share_by_arm_and_outcome"] = {     # share of that outcome's slots held by 5 days
        f"{a}|y={y}": float(v) for (a, y), v in by.agg(lambda v: v.nlargest(5).sum() / v.sum()).items()}
    if "today_cut" in ex.columns:
        rep["example_today_cut_share_by_arm_and_outcome"] = {
            f"{a}|y={y}": float(v) for (a, y), v in ex.groupby(["arm", "ex_y"])["today_cut"].mean().items()}
    if "memory_items" in ex.columns:
        g = ex.groupby(["arm", "ex_y"])["memory_items"]
        rep["example_memory_items_mean_by_arm_and_outcome"] = {f"{a}|y={y}": float(v) for (a, y), v in g.mean().items()}
        rep["example_share_with_memory_by_arm_and_outcome"] = {
            f"{a}|y={y}": float(v) for (a, y), v in g.agg(lambda v: (v > 0).mean()).items()}
    return rep


def main(argv=None) -> int:
    """Build and save the prompts for the memory-study target rows. Prints aggregates only."""
    import json

    from .features import build_features
    from .render import build_admissions
    from .runner import Config, load_saved_prompts, load_tables, restrict_rows_to_memory, select_rows
    from .storage import Store
    from .tokens import TokenCounter

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True, help="run folder that receives prompts/, icl/ and the kNN scores")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--restrict-to-memory", default="mem0,letta,cognee")
    ap.add_argument("--saved-no-memory", default=None, help="run folder whose saved today-only prompts must match")
    ap.add_argument("--memory", default=None, help="memory mode: saved-memory system for targets and examples (mem0)")
    ap.add_argument("--memory-budget", type=int, default=None, help="memory mode: token budget of each record")
    ap.add_argument("--saved-memory-prompts", default=None,
                    help="memory mode: run folder whose saved memory prompts at that budget must match")
    ap.add_argument("--prefix", default=PREFIX, help="arm name prefix; memory mode needs its own (iclm)")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--example-tokens", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-targets", type=int, default=None, help="limit for a trial")
    a = ap.parse_args(argv)

    if (a.memory is None) != (a.memory_budget is None):
        raise SystemExit("--memory and --memory-budget go together")
    if a.memory and (a.prefix == PREFIX or a.saved_no_memory):
        raise SystemExit("memory mode needs --prefix other than icl and --saved-memory-prompts, not --saved-no-memory")
    tc = TokenCounter(a.tokenizer)
    if tc.kind != "tokenizer":
        raise SystemExit("the tokenizer did not load; refusing to build prompts with the chars/4 fallback")
    tables = load_tables(Store(a.data))
    days = tables["ms_days"]
    pool = days[days["scored"].fillna(False).astype(bool)]
    if pool["cx_72h"].isna().any():
        raise SystemExit("a scored row has no cx_72h value")
    pool = pool[~pool["cx_72h"].astype(bool)]
    if a.memory:        # examples need a written memory, so the pool is the days that system processed
        pool = restrict_rows_to_memory(pool, a.memory)
    pool = pool[["hadm_id", "subject_id", "day_index", "y"]].sort_values(["hadm_id", "day_index"]).reset_index(drop=True)
    pool["group"] = pool["subject_id"].map(patient_group)
    y_adm = tables["ms_sample_adm"].set_index("hadm_id")["y_adm"].astype(int)
    pool["y_adm"] = pool["hadm_id"].map(y_adm)
    if pool["y_adm"].isna().any():
        raise SystemExit("a pool admission is missing from ms_sample_adm")
    targets = restrict_rows_to_memory(select_rows(days, "s0"), a.restrict_to_memory)
    if targets["cx_72h"].isna().any():
        raise SystemExit("a target row has no cx_72h value")
    targets = targets[~targets["cx_72h"].astype(bool)].reset_index(drop=True)
    if a.max_targets:
        targets = targets.iloc[:a.max_targets].reset_index(drop=True)
    pool_keys = set(zip(pool["hadm_id"].astype(int), pool["day_index"].astype(int)))
    if not all((int(h), int(d)) in pool_keys for h, d in zip(targets["hadm_id"], targets["day_index"])):
        raise SystemExit("a target row is not in the example pool")
    feats, sets = build_features(tables["ms_events"], pool[["hadm_id", "subject_id", "day_index"]], tables["ms_sample_adm"])
    feats = pool[["hadm_id", "day_index"]].merge(feats, on=["hadm_id", "day_index"], how="left")
    Zs = standardize_by_group(feats[sets["current"]], pool["group"].to_numpy())
    print(f"non-infected example candidates (never-infected admissions): "
          f"{int(((pool['y'] == 0) & (pool['y_adm'] == 0)).sum())} of {int((pool['y'] == 0).sum())} non-infection days")
    print(f"pool: {len(pool)} scored primary days, {int(pool['y'].sum())} infection days, "
          f"{pool['hadm_id'].nunique()} admissions, {pool['subject_id'].nunique()} patients; "
          f"group sizes {pool.groupby('group').size().tolist()}; "
          f"infection days per group {pool.groupby('group')['y'].sum().tolist()}; "
          f"features used {sorted({z.shape[1] for z in Zs.values()})}")
    print(f"targets: {len(targets)} days, {int(targets['y'].sum())} infection days")
    admissions = build_admissions(tables["ms_sample_adm"], tables["ms_events"], tables["ms_notes"],
                                  pool["hadm_id"].unique())
    ctx = Context(tc)
    from .conditions import get_condition
    memory = get_condition(a.memory) if a.memory else None
    ref_cfg = Config(a.memory, VARIANT, a.memory_budget) if a.memory else Config("no_memory", VARIANT, NO_LIMIT)
    ref_cond = memory if a.memory else NoMemory()
    prompts, examples, knn = build_prompts(targets, pool, Zs, admissions, ctx, a.k, a.example_tokens, a.seed,
                                           memory=memory, memory_budget=a.memory_budget, prefix=a.prefix)
    saved = None
    saved_run = a.saved_memory_prompts if a.memory else a.saved_no_memory
    if saved_run:
        sp = load_saved_prompts(Store(saved_run), ref_cfg)
        saved = {key: v["user_text"] for key, v in sp.items()}
    elif a.memory:
        raise SystemExit("memory mode needs --saved-memory-prompts so the target part is checked")
    report = audit(prompts, examples, targets, pool, a.k, saved, prefix=a.prefix,
                   saved_cases=saved if a.memory else None)
    ex_sim = examples[examples["arm"] == arm_name(SIMILAR, a.k, a.prefix)]
    ex_rnd = examples[examples["arm"] == arm_name(RANDOM, a.k, a.prefix)]
    neg = examples[examples["ex_y"] == 0]
    report["share_of_non_infected_examples_from_infected_admissions"] = {
        arm: float(g["ex_hadm_id"].map(y_adm).mean()) for arm, g in neg.groupby("arm")}
    nm_rows, ref_today_cut = [], []
    for h, d in zip(targets["hadm_id"], targets["day_index"]):
        b = ref_cond.build(ctx, admissions[int(h)], int(d), ref_cfg.budget, VARIANT)
        if saved is not None and saved.get((int(h), int(d))) != b.user_text:
            raise SystemExit("a reference prompt differs from the saved prompt of that row")
        nm_rows.append({"hadm_id": int(h), "day_index": int(d), "condition": ref_cfg.condition, "variant": VARIANT,
                        "budget": ref_cfg.budget, "user_text": b.user_text, "prompt_tokens": b.n_tokens,
                        "truncated": b.truncated, "n_days_shown": b.n_days_shown,
                        "prompt_version": P.PROMPT_VERSION})
        ref_today_cut.append(today_block_cut(admissions[int(h)], int(d), b.user_text))
    no_mem = pd.DataFrame(nm_rows)
    if a.memory:
        ty = targets["y"].to_numpy(int)
        shown, cut = no_mem["n_days_shown"].to_numpy(), np.array(ref_today_cut, dtype=bool)
        by_y = lambda v: {"all": float(v.mean()), "y=1": float(v[ty == 1].mean()), "y=0": float(v[ty == 0].mean())}
        report["reference_share_with_memory"] = by_y(shown > 0)
        report["reference_memory_items_mean"] = by_y(shown.astype(float))
        report["reference_today_cut_share"] = by_y(cut)
    report["reference_config"] = ref_cfg.slug
    report["reference_tokens_mean"] = float(no_mem["prompt_tokens"].mean())
    report["reference_share_truncated"] = float(no_mem["truncated"].mean())
    report["tokens_max"][ref_cfg.slug] = int(no_mem["prompt_tokens"].max())
    report["distance_mean"] = {"similar_infected": float(ex_sim.loc[ex_sim["ex_y"] == 1, "distance"].mean()),
                               "similar_not_infected": float(ex_sim.loc[ex_sim["ex_y"] == 0, "distance"].mean()),
                               "random": float(ex_rnd["distance"].mean())}
    out = Store(a.out)
    for cond, df in prompts.items():
        out.write_parquet(f"prompts/{cond}__{VARIANT}__nolimit/part-0.parquet", df)
    out.write_parquet(f"prompts/{ref_cfg.slug}/part-0.parquet", no_mem)
    out.write_parquet("icl/examples.parquet", examples)
    out.write_parquet(f"scores/{arm_name(KNN, a.k, a.prefix)}__{VARIANT}__nolimit/part-0.parquet", knn)
    out.write_json("icl/audit.json", {**report, "k": a.k, "example_tokens": None if a.memory else a.example_tokens,
                                      "seed": a.seed, "reference_rows": int(len(no_mem)),
                                      "tokenizer": a.tokenizer, "memory": a.memory,
                                      "memory_budget": a.memory_budget, "prefix": a.prefix})
    print("audit passed:", json.dumps(report, indent=1))
    print("ICL_PROMPTS_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
