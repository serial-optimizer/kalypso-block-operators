"""Workload plans (operators and prompts) and the experiment matrix."""

import itertools

D = "/data"
MEDEC = D + "/medec/medec_n64_sel{sel}.csv"
CNLI_LEFT = D + "/cnli/contracts_n{n}"
CNLI_RIGHT = D + "/cnli/hypotheses"

MEDEC_FILTER = (
    "The clinical note may contain one subtle, deliberately injected medical error in one numbered "
    "sentence (an incorrect diagnosis, pathogen, treatment, test, anatomy or clinical fact). About "
    "half of the notes contain such an error. Is there a medical error in the note?")
MEDEC_SENT_ID = ("Identify the numbered sentence that contains the medical error. Answer with the "
                 "sentence ID number only.")
MEDEC_CORRECT = ("Rewrite the erroneous numbered sentence with the medical error corrected. Answer "
                 "with the corrected sentence only.")

# MEDEC pipelines with a filter the model can answer and that has exact gold
# labels (the age and sex stated in the note).  The age threshold sets the
# selectivity: "older than" 55 / 34 / 21 passes 27 / 48 / 75 % of the notes.
MEDEC_ATTR = D + "/medec/medec_attr_n64.csv"
AGE_THR = {25: 55, 50: 34, 75: 21}


def age_filter(t):
    return f"Is the patient older than {t} years?"


SEX_FILTER = "Is the patient female (a woman or a girl)?"

# First filter of filter -> join -> filter: selectivity is controlled by the
# predicate; each predicate is a ContractNLI hypothesis, so it has gold labels.
CNLI_F1 = {
    "high": (5, "Does the agreement allow the Receiving Party to share some Confidential Information "
                "with some of the Receiving Party's employees?"),
    "med": (6, "Does the agreement allow the Receiving Party to share some Confidential Information "
               "with some third parties (such as consultants, agents or professional advisors)?"),
    "low": (13, "Does the agreement require the Receiving Party to destroy or return some Confidential "
                "Information upon termination of the agreement?"),
}
CNLI_JOIN = ("The candidate is a hypothesis about the LEFT RECORD, a non-disclosure agreement. They "
             "match if the contract entails the hypothesis: the contract clearly supports it.")
CNLI_F2 = ("The hypothesis grants the Receiving Party a permission (something it MAY do or that is "
           "allowed), rather than imposing an obligation or prohibition.")


def medec_ops(k=None, kmap=None, maps=2, filter_only=False, map_only=False, ans=(8, 64),
              fprompt=MEDEC_FILTER):
    def a(prompt, size, **x):
        d = {"prompt": prompt, **x}
        if size is not None:
            d["block_size"] = size
        return d
    if map_only:
        return [{"op": "sem_map", "args": a(MEDEC_SENT_ID, kmap, answer_tokens_per_row=ans[0])}]
    ops = [{"op": "sem_filter", "args": a(fprompt, k)}]
    if filter_only:
        return ops
    kmap = k if kmap is None else kmap
    ops.append({"op": "sem_map", "args": a(MEDEC_SENT_ID, kmap, answer_tokens_per_row=ans[0])})
    if maps > 1:
        ops.append({"op": "sem_map", "args": a(MEDEC_CORRECT, kmap, answer_tokens_per_row=ans[1])})
    return ops


def cnli_ops(sel="med", k1=None, j=None, k2=None, shape="1xj", kk=1, top_k=None, join_only=False,
             f2=True):
    f1 = {"op": "sem_filter", "args": {"prompt": CNLI_F1[sel][1]}}
    if k1 is not None:
        f1["args"]["block_size"] = k1
    jn = {"op": "join", "args": {"instruction": CNLI_JOIN, "right_table": CNLI_RIGHT}}
    if j is not None:
        jn["args"].update(block_size=j, join_shape=shape, k=kk)
        if top_k:
            jn["args"]["top_k"] = top_k
    f2o = {"op": "sem_filter", "args": {"prompt": CNLI_F2}}
    if k2 is not None:
        f2o["args"]["block_size"] = k2
    if join_only:
        return [jn]
    return [f1, jn, f2o] if f2 else [f1, jn]


def blk(policy="fixed", mode="pipelined", theta=0.5, linger_ms=50, ordering="none", output_mode="guided"):
    return {"policy": policy, "mode": mode, "theta": theta, "linger_ms": linger_ms,
            "ordering": ordering, "output_mode": output_mode}


POL = {"fixed": dict(policy="fixed"), "always": dict(policy="always"),
       "thr50": dict(policy="threshold", theta=0.5)}


def cells_for(wave: str, repeats: int):
    """Yield (group, cell) pairs; a group's cells run in one container."""
    cells = []

    def add(group, cid, data, ops, block):
        for r in range(repeats):
            cells.append((f"{group}/r{r}", {"cell_id": f"{cid}.r{r}", "group": group, "repeat": r,
                                            "data": data, "ops": ops, "block": block}))

    if wave in ("core", "all"):
        m = MEDEC.format(sel=50)
        add("medec_fmm", "medec_fmm.a_rowwise", m, medec_ops(), None)
        for k in (1, 2, 4, 8, 16, 32, 64):
            for pn, p in POL.items():
                add("medec_fmm", f"medec_fmm.k{k}.{pn}", m, medec_ops(k), blk(**p))
            add("medec_fmm", f"medec_fmm.k{k}.materialized", m, medec_ops(k),
                blk(mode="materialized", policy="always"))
        c = CNLI_LEFT.format(n=24)
        add("cnli_fjf", "cnli_fjf.a_rowwise", c, cnli_ops(), None)
        for j in (1, 4, 8, 17):
            for k1 in (1, 4):
                for pn, p in POL.items():
                    add("cnli_fjf", f"cnli_fjf.k{k1}.j{j}.{pn}", c, cnli_ops(k1=k1, j=j, k2=8), blk(**p))
                add("cnli_fjf", f"cnli_fjf.k{k1}.j{j}.materialized", c, cnli_ops(k1=k1, j=j, k2=8),
                    blk(mode="materialized", policy="always"))

    if wave in ("isolated", "all"):
        m = MEDEC.format(sel=50)
        add("iso_medec", "iso_medec_filter.a_rowwise", m, medec_ops(filter_only=True), None)
        add("iso_medec", "iso_medec_map.a_rowwise", m, medec_ops(map_only=True), None)
        for k in (1, 2, 4, 8, 16, 32, 64):
            for om in ("guided", "text"):
                add("iso_medec", f"iso_medec_filter.k{k}.{om}", m, medec_ops(k, filter_only=True),
                    blk(output_mode=om))
            add("iso_medec", f"iso_medec_map.k{k}.guided", m, medec_ops(kmap=k, map_only=True), blk())
        c = CNLI_LEFT.format(n=24)
        add("iso_join", "iso_join.a_rowwise", c, cnli_ops(join_only=True), None)
        for j in (1, 2, 4, 8, 17):
            for om in ("guided", "text"):
                add("iso_join", f"iso_join.1x{j}.{om}", c, cnli_ops(j=j, join_only=True), blk(output_mode=om))
        c8 = CNLI_LEFT.format(n=8)
        for kk, j in itertools.product((2, 4), (4, 8, 17)):
            add("iso_kxj", f"iso_join.{kk}x{j}.guided", c8, cnli_ops(j=j, shape="kxj", kk=kk, join_only=True),
                blk())
        for j in (4, 8, 17):
            add("iso_kxj", f"iso_join8.1x{j}.guided", c8, cnli_ops(j=j, join_only=True), blk())
        add("iso_kxj", "iso_join8.a_rowwise", c8, cnli_ops(join_only=True), None)
        # Trummer's model recommends putting every contract and every hypothesis
        # in one prompt (b1 = 24, b2 = 17); test the k x 17 line up to it.
        for kk in (2, 4, 8, 24):
            add("iso_trummer", f"iso_join.{kk}x17.guided", c, cnli_ops(j=17, shape="kxj", kk=kk, join_only=True),
                blk())

    if wave in ("selectivity", "all"):
        for sel in (25, 50, 75):
            m = MEDEC.format(sel=sel)
            add("sel_medec", f"sel_medec.s{sel}.a_rowwise", m, medec_ops(), None)
            for k in (8, 16):
                for pn, p in POL.items():
                    add("sel_medec", f"sel_medec.s{sel}.k{k}.{pn}", m, medec_ops(k), blk(**p))
        c = CNLI_LEFT.format(n=24)
        for sel in ("low", "med", "high"):
            add("sel_cnli", f"sel_cnli.{sel}.a_rowwise", c, cnli_ops(sel=sel), None)
            for pn, p in POL.items():
                add("sel_cnli", f"sel_cnli.{sel}.k1.j8.{pn}", c, cnli_ops(sel=sel, k1=1, j=8, k2=8), blk(**p))

    if wave in ("fanout", "all"):
        c = CNLI_LEFT.format(n=24)
        for tk in (4, 8, 12, 17):
            add("fanout", f"fanout.top{tk}.j{tk}", c, cnli_ops(k1=1, j=tk, k2=8, top_k=tk), blk(policy="fixed"))
            add("fanout", f"fanout.top{tk}.j1", c, cnli_ops(k1=1, j=1, k2=8, top_k=tk), blk(policy="always"))

    if wave in ("linger", "all"):
        c = CNLI_LEFT.format(n=24)
        m = MEDEC.format(sel=50)
        for lg in (0, 20, 100, 500, 2000, None):
            name = "inf" if lg is None else str(lg)
            add("linger", f"linger_cnli.l{name}", c, cnli_ops(k1=1, j=4, k2=8),
                blk(policy="always", linger_ms=lg))
            add("linger", f"linger_medec.l{name}", m, medec_ops(16), blk(policy="always", linger_ms=lg))

    if wave in ("ordering", "all"):
        for sel in (25, 50):
            m = MEDEC.format(sel=sel)
            for k in (8, 16):
                for o in ("none", "survival", "survival_proposal", "random"):
                    add("ordering", f"ordering.s{sel}.k{k}.{o}", m, medec_ops(k),
                        blk(policy="always", ordering=o))

    # ---- MEDEC pipelines with the age / sex filters (replace the error filter,
    # on which Qwen3-4B has no skill, in the pipeline experiments)
    A = MEDEC_ATTR
    if wave in ("core2", "all2"):
        fp = age_filter(AGE_THR[50])
        add("mage_fmm", "mage_fmm.a_rowwise", A, medec_ops(fprompt=fp), None)
        for k in (1, 2, 4, 8, 16, 32, 64):
            for pn, p in POL.items():
                add("mage_fmm", f"mage_fmm.k{k}.{pn}", A, medec_ops(k, fprompt=fp), blk(**p))
            add("mage_fmm", f"mage_fmm.k{k}.materialized", A, medec_ops(k, fprompt=fp),
                blk(mode="materialized", policy="always"))
    if wave in ("selectivity2", "all2"):
        for sel, t in AGE_THR.items():
            fp = age_filter(t)
            add("sel_mage", f"sel_mage.s{sel}.a_rowwise", A, medec_ops(fprompt=fp), None)
            for k in (8, 16):
                for pn, p in POL.items():
                    add("sel_mage", f"sel_mage.s{sel}.k{k}.{pn}", A, medec_ops(k, fprompt=fp), blk(**p))
            for th in (0.25, 0.75):
                add("sel_mage", f"sel_mage.s{sel}.k16.thr{int(th * 100)}", A, medec_ops(16, fprompt=fp),
                    blk(policy="threshold", theta=th))
    if wave in ("linger2", "all2"):
        fp = age_filter(AGE_THR[50])
        for lg in (0, 20, 100, 500, 2000, None):
            name = "inf" if lg is None else str(lg)
            add("linger_mage", f"linger_mage.l{name}", A, medec_ops(16, fprompt=fp),
                blk(policy="always", linger_ms=lg))
    if wave in ("ordering2", "all2"):
        add("ord_sex", "ord_sex.a_rowwise", A, medec_ops(fprompt=SEX_FILTER), None)
        for k in (8, 16, 32):
            for o in ("none", "survival", "survival_proposal", "random"):
                add("ord_sex", f"ord_sex.k{k}.{o}", A, medec_ops(k, fprompt=SEX_FILTER),
                    blk(policy="always", ordering=o))
    if wave in ("recovery", "all2"):
        # Force truncation on the real model: the corrected-sentence map with a
        # too-small output budget per row.  Shows detection and recovery cost.
        for atr in (4, 12, 24, 64):
            for om in ("guided", "text"):
                ops = [{"op": "sem_map", "args": {"prompt": MEDEC_CORRECT, "block_size": 8,
                                                  "answer_tokens_per_row": atr}}]
                add("recovery", f"recovery.map8.a{atr}.{om}", A, ops, blk(output_mode=om))
        add("recovery", "recovery.map.a_rowwise", A,
            [{"op": "sem_map", "args": {"prompt": MEDEC_CORRECT}}], None)
    return cells
