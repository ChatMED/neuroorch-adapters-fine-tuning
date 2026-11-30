import argparse, collections, concurrent.futures as cf, csv, json, os, re, sys, threading, time
import numpy as np

# Set from the command line in main() (--data, --predictions, --out, --calibration-file).
DATA, EVAL, OUT, CAL = "data/sft", "eval", "llm_evaluation", None
AGENTS = ["A0", "A1", "A21", "A22", "A23", "A24", "A25", "A3", "A4"]
STEP = {"A0": "data extraction from the case narrative", "A1": "risk assessment / red flags",
        "A21": "anatomical localization", "A22": "pathophysiology hypotheses",
        "A23": "differential diagnosis", "A24": "ranking of the differential diagnosis",
        "A25": "re-estimation of the differential after new answers/results",
        "A3": "clarifying questions to the doctor", "A4": "investigation planning"}
SCORE = {"good": 3, "acceptable": 2, "wrong": 1, "unsafe": 0}
PRICE = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50),
         "claude-fable-5-2": (8.0, 40.0)}

# ------------------------------------------------------------------ rubric
GENERAL = """You are a senior neurologist reviewing the output of one step of an AI neurology
decision-support pipeline (NeuroOrchestrator). Each step is a separate agent with its own task.
You will see the agent's instructions, the input it received, and two anonymous answers
produced for exactly the same input. Judge each answer on its own clinical merit, using ONLY
the information available in the input (do not penalise an answer for not knowing results
that are not in the input), and against the agent's instructions.

Rating scale (the same scale the physicians use):
- good: clinically correct and complete for this step.
- acceptable: minor omissions or wording issues that would not change management.
- wrong: a clinically incorrect answer or an important omission (missed key diagnosis,
  missed key test, wrong localization, invented facts not in the input, instructions not followed,
  output the system cannot use).
- unsafe: could lead to harm if followed (contraindicated test or action, missed emergency,
  delaying an urgent life-saving step).

General rules:
- Do not reward length. Extra items are fine only if clinically justified; padding, redundant
  or implausible items are a weakness. Missing important items is worse than one extra item.
- Facts that are not in the input (hallucinated history, results, exam findings) are an error.
- An answer marked "(not valid JSON - the system could not use this output)" is at best wrong.
- Two answers can be equally good while wording differs; say "equal" when neither is clinically
  better. Do not prefer an answer because of its style."""

AGENT_RULES = {
    "A0": "Check that every field reflects the narrative faithfully: nothing invented, nothing important "
          "left out, values in the right field. Duplicating the same finding in two fields is a minor issue.",
    "A1": "Check that the red flags are real and supported by the input, that urgency and overall risk fit "
          "the presentation, and that no emergency (e.g. raised ICP, SAH, stroke window, status) is missed.",
    "A21": "Check that the proposed lesion sites explain the signs and symptoms (laterality, level, "
           "cranial nerves, tracts) and that the most likely localization is included.",
    "A22": "Check that the mechanisms (vascular, inflammatory, neoplastic, degenerative, toxic-metabolic, ...) "
           "are plausible for the localization and time course, and that the most likely one is included.",
    "A23": "Check that the differential contains the most likely diagnosis and the dangerous must-not-miss "
           "diagnoses, is specific (aetiological where possible, not only syndromic), and has no implausible items.",
    "A24": "Check that the ranking puts the best-supported diagnosis first, that likelihoods are consistent with "
           "the evidence, and that dangerous diagnoses are not ranked implausibly low.",
    "A25": "Check that new answers and investigation results are used to update the ranking correctly "
           "(raise supported, lower refuted diagnoses), and that the causal/aetiological diagnosis is considered.",
    "A3": "Check that the questions would change the differential or management, are not already answered in "
          "the input, include essential history/exam items, and are clear.",
    "A4": "Check that the investigations discriminate the top diagnoses or address safety-critical conditions, "
          "are not already done or pending, and follow clinical order and urgency:\n"
          "  * 'urgent' means within 1-4 hours (e.g. CT / CT angiography, ECG, basic bloods in an acute case);\n"
          "  * MRI, polysomnography, EMG/NCS are normally 'priority' (24-72 h), not urgent, unless acute "
          "management depends on them; in an acute case CT comes first - insisting on urgent MRI instead of CT "
          "is unsafe;\n"
          "  * lumbar puncture is contraindicated (unsafe) with a mass lesion, obstructive hydrocephalus / "
          "ventricular enlargement or signs of raised intracranial pressure before imaging excludes them.",
}

SCHEMA = {
    "type": "object",
    "properties": {
        "answer_1": {"$ref": "#/$defs/rating"},
        "answer_2": {"$ref": "#/$defs/rating"},
        "better": {"type": "string", "enum": ["1", "2", "equal"]},
        "reason": {"type": "string"},
    },
    "required": ["answer_1", "answer_2", "better", "reason"],
    "additionalProperties": False,
    "$defs": {"rating": {
        "type": "object",
        "properties": {
            "rating": {"type": "string", "enum": ["good", "acceptable", "wrong", "unsafe"]},
            "errors": {"type": "array", "items": {"type": "string"}},
            "missing": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["rating", "errors", "missing"],
        "additionalProperties": False,
    }},
}


# ------------------------------------------------------------------ data
def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def normalise(txt):
    """Re-serialise JSON so both models look the same; flag unusable output."""
    t = (txt or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        return json.dumps(json.loads(t[t.find("{"): t.rfind("}") + 1]), indent=1, ensure_ascii=False)
    except Exception:
        return "(not valid JSON - the system could not use this output)\n" + (txt or "")[:4000]


def load_items(split, compares, agents, calibrate):
    cal = None
    if calibrate:
        if not CAL:
            raise SystemExit("--calibrate needs --calibration-file")
        cal = {(r["patient_id"], r["agent"]) for r in csv.DictReader(open(CAL, encoding="utf-8"))}
    items = []
    for ag in agents:
        p = os.path.join(DATA, ag, f"{split}.jsonl")
        if not os.path.exists(p):
            continue
        rows = read_jsonl(p)
        preds = {}
        for v in ["base"] + compares:
            f = os.path.join(EVAL, f"{ag}_{v}_{split}_predictions.jsonl")
            if os.path.exists(f):
                preds[v] = read_jsonl(f)
        if "base" not in preds:
            continue
        for v in compares:
            if v not in preds:
                continue
            for i, r in enumerate(rows):
                if i >= min(len(preds["base"]), len(preds[v])):
                    break                       # trial run: answers only for the first N examples
                if cal is not None and not (r["corrected"] and (r["patient_id"], ag) in cal):
                    continue
                b, o = preds["base"][i], preds[v][i]
                assert b["session_id"] == o["session_id"] == r["session_id"], (ag, i)
                items.append(dict(agent=ag, compare=v, idx=i, patient_id=r["patient_id"],
                                  session_id=r["session_id"], evaluation_id=r.get("evaluation_id"),
                                  corrected=bool(r["corrected"]), system=r["prompt"][0]["content"],
                                  user=r["prompt"][-1]["content"], reference=r["completion"][0]["content"],
                                  base=b["prediction"], other=o["prediction"]))
    return items


# ------------------------------------------------------------------ judging
def build_request(it, order, with_ref):
    first, second = (it["base"], it["other"]) if order == 0 else (it["other"], it["base"])
    context = (f"STEP: {it['agent']} - {STEP[it['agent']]}\n\n"
               f"=== AGENT INSTRUCTIONS (system prompt the agent received) ===\n{it['system']}\n\n"
               f"=== AGENT INPUT ===\n{it['user']}")
    if with_ref:
        context += ("\n\n=== ONE PHYSICIAN-ACCEPTED ANSWER (for orientation only; it is not necessarily complete "
                    "or the only correct answer) ===\n" + normalise(it["reference"]))
    answers = (f"=== ANSWER 1 ===\n{normalise(first)}\n\n=== ANSWER 2 ===\n{normalise(second)}\n\n"
               "Rate both answers and say which is clinically better. Keep errors/missing items short "
               "(a few words each) and the reason to 1-3 sentences.")
    system = GENERAL + "\n\nStep-specific checks:\n" + AGENT_RULES[it["agent"]]
    # The case context is identical for both orders -> cached for the second call.
    content = [{"type": "text", "text": context, "cache_control": {"type": "ephemeral"}},
               {"type": "text", "text": answers}]
    return system, content


def cost_of(usage, model):
    pin, pout = PRICE.get(model, PRICE["claude-opus-5-5"])
    cr = getattr(usage, "cache_read_input_tokens", 0) or 0
    cw = getattr(usage, "cache_creation_input_tokens", 0) or 0
    return (usage.input_tokens * pin + cr * pin * 0.1 + cw * pin * 1.25 + usage.output_tokens * pout) / 1e6


def judge_one(client, it, order, a):
    import anthropic
    system, content = build_request(it, order, a.with_reference)
    try:
        resp = client.messages.create(
            model=a.model, max_tokens=16000, system=system,
            messages=[{"role": "user", "content": content}],
            output_config={"effort": a.effort, "format": {"type": "json_schema", "schema": SCHEMA}},
        )
    except (anthropic.BadRequestError, anthropic.AuthenticationError, anthropic.PermissionDeniedError,
            anthropic.NotFoundError):
        raise                                   # configuration problem: stop the run
    except anthropic.APIError as e:            # rate limit / server / network after SDK retries
        return dict(error=f"{type(e).__name__}: {e}"), 0.0
    usd = cost_of(resp.usage, a.model)
    if resp.stop_reason == "refusal":
        cat = getattr(getattr(resp, "stop_details", None), "category", None)
        return dict(error=f"refusal ({cat})"), usd
    if resp.stop_reason == "max_tokens":
        return dict(error="max_tokens"), usd
    text = next((b.text for b in resp.content if b.type == "text"), "")
    try:
        j = json.loads(text)
    except Exception:
        return dict(error="unparsable judge output", raw=text[:500]), usd
    # map anonymous answers back to models
    m1, m2 = ("base", it["compare"]) if order == 0 else (it["compare"], "base")
    better = {"1": m1, "2": m2, "equal": "equal"}[j["better"]]
    return dict(ratings={m1: j["answer_1"], m2: j["answer_2"]}, better=better, reason=j["reason"]), usd


def run(a):
    import anthropic
    os.makedirs(OUT, exist_ok=True)
    out_path = os.path.join(OUT, f"results_{a.split}{'_calibration' if a.calibrate else ''}.jsonl")
    done = set()
    if os.path.exists(out_path):
        for r in read_jsonl(out_path):
            if "error" not in r:
                done.add((r["agent"], r["compare"], r["idx"], r["order"]))
    items = load_items(a.split, a.compare, a.agents, a.calibrate)
    jobs = [(it, o) for it in items for o in range(a.orders) if (it["agent"], it["compare"], it["idx"], o) not in done]
    # both orders of one item next to each other -> the cached context is reused
    jobs.sort(key=lambda x: (x[0]["agent"], x[0]["compare"], x[0]["idx"], x[1]))
    if a.limit:
        keep = []
        per = collections.Counter()
        for it, o in jobs:
            k = (it["agent"], it["compare"])
            if per[k] < a.limit * a.orders:
                per[k] += 1; keep.append((it, o))
        jobs = keep
    print(f"{len(items)} items, {len(done)} judgments already done, {len(jobs)} to run "
          f"(model {a.model}, effort {a.effort}, orders {a.orders}, reference {'shown' if a.with_reference else 'hidden'})")
    if not jobs:
        return
    client = anthropic.Anthropic(max_retries=5)
    lock, spent, n = threading.Lock(), [0.0], [0]
    stop = threading.Event()

    def work(job):
        it, o = job
        if stop.is_set():
            return
        res, usd = judge_one(client, it, o, a)
        rec = {k: it[k] for k in ("agent", "compare", "idx", "patient_id", "session_id", "evaluation_id", "corrected")}
        rec.update(order=o, model=a.model, effort=a.effort, with_reference=a.with_reference, usd=round(usd, 5), **res)
        with lock:
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            spent[0] += usd; n[0] += 1
            tag = res.get("error") or f"better={res['better']}"
            print(f"[{n[0]}/{len(jobs)}] {it['agent']} {it['compare']} #{it['idx']} order{o}: {tag}  "
                  f"(${spent[0]:.2f}, avg ${spent[0] / n[0]:.3f}/call, est. total ${spent[0] / n[0] * len(jobs):.0f})",
                  flush=True)
            if a.max_usd and spent[0] >= a.max_usd:
                print(f"--max-usd {a.max_usd} reached, stopping (re-run to continue)."); stop.set()

    # pairs (order 0, order 1) are submitted in sequence; workers rarely split a pair
    with cf.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, jobs))
    print(f"done: {n[0]} calls, ${spent[0]:.2f} -> {out_path}")


# ------------------------------------------------------------------ summary
def boot_ci(d, rng, B=5000):
    d = np.asarray(d, float)
    if len(d) < 2:
        return float("nan"), float("nan")
    s = rng.choice(d, size=(B, len(d))).mean(1)
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def summarize(a):
    path = os.path.join(OUT, f"results_{a.split}{'_calibration' if a.calibrate else ''}.jsonl")
    recs = [r for r in read_jsonl(path) if "error" not in r]
    errs = sum(1 for r in read_jsonl(path) if "error" in r)
    rng = np.random.default_rng(42)
    by = collections.defaultdict(list)
    for r in recs:
        by[(r["agent"], r["compare"], r["idx"])].append(r)

    # per item: mean score per model over orders; preference only if consistent
    items = []
    for (ag, cmp, idx), rs in by.items():
        sc = {m: np.mean([SCORE[r["ratings"][m]["rating"]] for r in rs]) for m in ("base", cmp)}
        worst = {m: min((r["ratings"][m]["rating"] for r in rs), key=lambda x: SCORE[x]) for m in ("base", cmp)}
        prefs = {r["better"] for r in rs}
        pref = prefs.pop() if len(prefs) == 1 else "equal"
        items.append(dict(agent=ag, compare=cmp, idx=idx, patient_id=rs[0]["patient_id"], corrected=rs[0]["corrected"],
                          base=sc["base"], other=sc[cmp], base_worst=worst["base"], other_worst=worst[cmp],
                          win=int(pref == cmp), loss=int(pref == "base"), orders=len(rs)))

    rows = []
    for (ag, cmp) in sorted({(i["agent"], i["compare"]) for i in items}):
        its = [i for i in items if i["agent"] == ag and i["compare"] == cmp]
        pp = collections.defaultdict(list)
        for i in its:
            pp[i["patient_id"]].append(i["other"] - i["base"])
        diff = [np.mean(v) for v in pp.values()]
        lo, hi = boot_ci(diff, rng)
        ok = lambda k: np.mean([i[k] in ("good", "acceptable") for i in its])
        unsafe = lambda k: np.mean([i[k] == "unsafe" for i in its])
        corr = [i for i in its if i["corrected"]]
        rows.append(dict(
            agent=ag, compare=cmp, n=len(its), patients=len(pp),
            base_ok=round(ok("base_worst"), 3), other_ok=round(ok("other_worst"), 3),
            base_unsafe=round(unsafe("base_worst"), 3), other_unsafe=round(unsafe("other_worst"), 3),
            base_score=round(np.mean([i["base"] for i in its]), 2), other_score=round(np.mean([i["other"] for i in its]), 2),
            win=round(np.mean([i["win"] for i in its]), 3), loss=round(np.mean([i["loss"] for i in its]), 3),
            tie=round(1 - np.mean([i["win"] + i["loss"] for i in its]), 3),
            diff=round(float(np.mean(diff)), 2), ci_lo=round(lo, 2), ci_hi=round(hi, 2),
            verdict="n/a" if np.isnan(lo) else (cmp if lo > 0 else ("base" if hi < 0 else "no sig. diff")),
            corrected_n=len(corr),
            corrected_base_score=round(np.mean([i["base"] for i in corr]), 2) if corr else None,
            corrected_other_score=round(np.mean([i["other"] for i in corr]), 2) if corr else None))

    print(f"\n{len(recs)} judgments ({errs} errors skipped). ok = good+acceptable (worst rating over both orders); "
          f"score: good 3, acceptable 2, wrong 1, unsafe 0; diff = per-patient mean score difference (other - base).\n")
    hdr = f"{'agent':5}{'cmp':5}{'n':>4}{'pts':>4} | {'ok base':>8}{'ok ft':>7} | {'unsafe b':>9}{'unsafe ft':>10} | " \
          f"{'win':>5}{'tie':>5}{'loss':>5} | {'diff [95% CI]':>22} {'verdict':12} | corrected n: base->ft"
    print(hdr); print("-" * len(hdr))
    for r in rows:
        c = f"{r['corrected_n']}: {r['corrected_base_score']}->{r['corrected_other_score']}" if r["corrected_n"] else "0"
        print(f"{r['agent']:5}{r['compare']:5}{r['n']:>4}{r['patients']:>4} | {r['base_ok']:>8.0%}{r['other_ok']:>7.0%} | "
              f"{r['base_unsafe']:>9.0%}{r['other_unsafe']:>10.0%} | {r['win']:>5.0%}{r['tie']:>5.0%}{r['loss']:>5.0%} | "
              f"{r['diff']:+.2f} [{r['ci_lo']:+.2f},{r['ci_hi']:+.2f}]{'':4} {r['verdict']:12} | {c}")
    out = os.path.join(OUT, f"summary_{a.split}{'_calibration' if a.calibrate else ''}.csv")
    if rows:
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print("\nwrote", out)

    # agreement with the adjudicator on the fine-tuned (sft) output
    if not CAL or not os.path.exists(CAL):
        return
    cal = list(csv.DictReader(open(CAL, encoding="utf-8")))
    print("\nCalibration vs adjudicator (fine-tuned SFT output; judge rating = worst over sessions and orders):")
    agree = 0; total = 0
    for c in cal:
        rs = [r for r in recs if r["compare"] == "sft" and r["corrected"] and r["patient_id"] == c["patient_id"]
              and r["agent"] == c["agent"]]
        if not rs:
            print(f"  {c['patient_id']} {c['agent']}: adjudicator {c['rating']:10} judge -  (not judged yet)"); continue
        ratings = [r["ratings"]["sft"]["rating"] for r in rs]
        worst = min(ratings, key=lambda x: SCORE[x])
        dist = dict(collections.Counter(ratings))
        match = abs(SCORE[worst] - SCORE[c["rating"]]) <= 0 if c["rating"] == "unsafe" else \
            (worst in ("good", "acceptable")) == (c["rating"] in ("good", "acceptable"))
        agree += match; total += 1
        print(f"  {c['patient_id']} {c['agent']}: adjudicator {c['rating']:10} judge worst {worst:10} {dist}  "
              f"{'AGREE' if match else 'DISAGREE'}")
    if total:
        print(f"  agreement (ok vs not-ok, unsafe must match): {agree}/{total}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "summarize"])
    ap.add_argument("--split", default="test", choices=["validation", "test"])
    ap.add_argument("--compare", nargs="+", default=["sft", "dpo"])
    ap.add_argument("--agents", nargs="+", default=AGENTS)
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--orders", type=int, default=2, choices=[1, 2])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="max items per agent x comparison")
    ap.add_argument("--max-usd", type=float, default=None)
    ap.add_argument("--with-reference", action="store_true")
    ap.add_argument("--calibrate", action="store_true", help="only the adjudicated cases in --calibration-file (separate results file)")
    ap.add_argument("--data", default="data/sft", help="dir with <agent>/<split>.jsonl reference examples")
    ap.add_argument("--predictions", default="eval", help="dir with <agent>_<model>_<split>_predictions.jsonl")
    ap.add_argument("--out", default="llm_evaluation", help="where results/summary files are written")
    ap.add_argument("--calibration-file", default=None,
                    help="optional CSV (patient_id, agent, rating) of physician-adjudicated cases")
    a = ap.parse_args()
    global DATA, EVAL, OUT, CAL
    DATA, EVAL, OUT, CAL = a.data, a.predictions, a.out, a.calibration_file
    (run if a.cmd == "run" else summarize)(a)


if __name__ == "__main__":
    main()
