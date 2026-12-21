"""Evidence-bound constraints for the opt-in critique protocol."""

import re
from dataclasses import dataclass, asdict

from pref_sdpo.evidence import EXAMPLE, QUOTE, GLOBAL, FORM, content_pairs
from pref_sdpo.replay import fingerprint

NUMBERS = dict(
    zip(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split(),
        range(21),
    )
)
NUMBERS["single"] = 1
UNIT = r"(?:sentence|word|paragraph|bullet(?: point)?|list item|item|line|character|token|example|page|section)"
QUANTITY = re.compile(
    r"(?<!\w)(?P<n>\d+)(?:\s*(?:-|to|through|and)\s*(?P<m>\d+))?"
    r"(?P<post>\s+or (?:fewer|less|more))?[ -]+"
    r"(?:(?:brief|concise|short|complete|clear|simple|full|direct) )*"
    rf"(?P<unit>{UNIT})s?\b"
)
NEG = re.compile(r"\b(?:avoid|omit|without|never|no|not|exclude|forbid|skip|don't)\b")
SHIFT = re.compile(
    r"\b(?:instead|from now on|going forward|change (?:it|this|the limit) to|no longer)\b",
    re.I,
)
LOCAL = re.compile(
    r"\b(?:this (?:answer|response|task|question) only|for this (?:answer|response|task|question)|just this once)\b",
    re.I,
)


@dataclass(frozen=True, order=True)
class Constraint:
    dimension: str
    operator: str
    lower_bound: int | None
    upper_bound: int | None
    unit: str
    scope: str
    polarity: str


def parse(text):
    """Return exact predicates. Unknown quantities cannot authorize a rule."""
    result = set()
    text = text.lower().replace("–", "-").replace("—", "-").replace("’", "'")
    if re.search(
        r"\b(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[ -](?:one|two|three|four|five|six|seven|eight|nine)\b|\d+\.\d+",
        text,
    ):
        raise ValueError("ambiguous_quantity")
    text = re.sub(
        r"\b(" + "|".join(NUMBERS) + r")\b", lambda m: str(NUMBERS[m[0]]), text
    )
    for part in re.split(r"[;\n.!?]+|,\s+", text):
        part = re.sub(r"\s+", " ", part.strip())
        if re.search(
            r"\b(?:thirty|forty|fifty|sixty|seventy|eighty|ninety|dozen|hundred|thousand|few|several|twenty-[a-z]+)\b|[<>≤≥]|\d+\s*[/+%]",
            part,
        ):
            raise ValueError("ambiguous_quantity")
        rest = list(part)
        for match in QUANTITY.finditer(part):
            rest[match.start() : match.end()] = " " * len(match[0])
            prefix, suffix = part[: match.start()], part[match.end() :]
            unit = (
                match["unit"]
                .replace("bullet point", "bullet")
                .replace("list item", "item")
            )
            a, b = int(match["n"]), match["m"]
            post = (match["post"] or "").strip()
            if b:
                if int(b) < a or ("and" in match[0] and "between" not in prefix):
                    raise ValueError("ambiguous_range")
                op, lo, hi = "range", a, int(b)
            elif (
                post in ("or fewer", "or less")
                or re.search(
                    r"(?:at most|up to|no more than|maximum(?: of)?|limit(?:ed)? to) $",
                    prefix,
                )
                or re.match(r" (?:max(?:imum)?|or less)\b", suffix)
            ):
                op, lo, hi = "max", None, a
            elif post == "or more" or re.search(
                r"(?:at least|no fewer than|minimum(?: of)?) $", prefix
            ):
                op, lo, hi = "min", a, None
            elif re.search(r"(?:under|less than|fewer than|below) $", prefix):
                op, lo, hi = "max", None, a - 1
            elif re.search(r"(?:over|more than|above) $", prefix):
                op, lo, hi = "min", a + 1, None
            elif re.search(r"(?:about|around|approximately|roughly) $", prefix):
                op, lo, hi = "approx", a, a
            else:
                op, lo, hi = "exact", a, a
            scope_match = re.match(
                rf" (?:per|in each|for each|in every|for every) ({UNIT})s?\b", suffix
            ) or re.search(rf"(?:each|every|per|limit|keep) ({UNIT})s?\b", prefix)
            scope = scope_match[1] if scope_match else "response"
            if scope == unit and not re.search(r"\b(each|every|per)\b", part):
                scope = "response"
            polarity = (
                "deny"
                if NEG.search(re.sub(r"no (?:more|fewer) than", "", prefix))
                else "require"
            )
            result.add(Constraint("quantity", op, lo, hi, unit, scope, polarity))
        if re.search(r"\d", "".join(rest)):
            raise ValueError("unbound_number")
        for form in FORM.finditer(part):
            name = form[0].rstrip("s").replace("bulleted", "bullet")
            prefix = re.sub(r"no (?:more|fewer) than", "", part[: form.start()])
            polarity = "deny" if NEG.search(prefix) else "require"
            result.add(
                Constraint("format", "present", None, None, name, "response", polarity)
            )
    return result


def clean_feedback(text):
    return EXAMPLE.sub(" ", QUOTE.sub(" ", text)).strip()


def observe(memory, event, query, answer, raw):
    clean = clean_feedback(raw)
    if LOCAL.search(clean) or not clean:
        return
    qid = fingerprint(query)
    if SHIFT.search(clean) and not any(
        row["query"] == qid for row in memory.semantic_sources
    ):
        memory.semantic_sources.clear()
        memory.evidence_support.clear()
        memory.current_rubric = ""
        memory.stm.clear()
        memory.ltm.clear()
        event["shift_detected"] = True
    for clause in re.split(r"[;\n.!?]+", clean):
        clause = clause.strip(" ,")
        if not clause or (
            content_pairs(clause) & content_pairs(query) and not GLOBAL.search(clean)
        ):
            continue
        try:
            facts = parse(clause)
        except ValueError:
            continue
        if any(f.dimension == "quantity" for f in facts):
            # A cold-start quantitative preference needs independent support.
            # Keep standalone qualitative clauses, never fabricate a bound.
            for fragment in re.split(
                r"[,;]|\b(?:in|to|while limiting|limit to)\b", clause
            ):
                from pref_sdpo.memory import infer_all_dimensions

                fragment = fragment.strip()
                if len(fragment) >= 10 and infer_all_dimensions(fragment):
                    try:
                        if parse(fragment):
                            continue
                    except ValueError:
                        continue
                    memory.semantic_sources.append(
                        dict(
                            text=fragment,
                            query=qid,
                            round=event["round"],
                            global_rule=False,
                            id=fingerprint([event["round"], qid, fragment]),
                            facts=[],
                        )
                    )
        memory.semantic_sources.append(
            dict(
                text=clause,
                query=qid,
                round=event["round"],
                global_rule=bool(GLOBAL.search(clean) or SHIFT.search(clean)),
                id=fingerprint([event["round"], qid, clause]),
                facts=[asdict(f) for f in sorted(facts, key=str)],
            )
        )


def active(sources):
    hits = {}
    for row in sources:
        for fact in row["facts"]:
            hits.setdefault(Constraint(**fact), set()).add(row["query"])
    return [
        row
        for row in sources
        if row["global_rule"]
        or all(
            f["dimension"] != "quantity" or len(hits[Constraint(**f)]) >= 2
            for f in row["facts"]
        )
    ]


def decision(text, sources, *, complete=True):
    from pref_sdpo.memory import infer_all_dimensions

    facts = {Constraint(**f) for row in sources for f in row["facts"]}
    evidence = " ".join(row["text"] for row in sources)
    try:
        proposed = parse(text)
    except ValueError as exc:
        return str(exc)
    if not text.strip() or not evidence.strip():
        return "missing_evidence"
    if proposed - facts:
        return "unsupported_constraint"
    for line in text.splitlines():
        if (
            line.strip()
            and not infer_all_dimensions(line)
            and not parse(line)
            and not content_pairs(line) & content_pairs(evidence)
        ):
            return "unrelated_rule"
    extra = set(infer_all_dimensions(text)) - set(infer_all_dimensions(evidence))
    # "fewer" can be inferred as a qualitative brevity cue. Compare its
    # quantitative meaning first, without ignoring other style dimensions.
    if any(f.dimension == "quantity" and f.operator == "max" for f in proposed):
        extra.discard(("length", "concise"))
    if extra:
        return "unsupported_axis"
    if complete and facts - proposed:
        return "missing_constraint"
    return "accepted"


def validate(text, sources, stage, audit, complete=True):
    reason = decision(text, sources, complete=complete)
    try:
        proposed = [asdict(f) for f in sorted(parse(text), key=str)]
    except ValueError:
        proposed = []
    audit.append(
        dict(
            stage=stage,
            candidate=text,
            reason=reason,
            constraints=proposed,
            evidence_ids=[r["id"] for r in sources],
            source_rounds=[r["round"] for r in sources],
        )
    )
    return reason == "accepted"


def finalize(record, sources, compiled, history, incumbent, audit):
    text = record["active_rubric"]
    deferred = (record["round"] in (1, 2) and not compiled and not history
                and not text and not incumbent and not record["teacher_rollouts"])
    if deferred:
        audit.append(dict(stage="awaiting_first_compile", reason="deferred"))
    else:
        if not validate(text, sources, "final" if compiled else "retained", audit):
            return False, False
    seal(record, sources, deferred)
    return not deferred, deferred


def seal(record, sources, deferred=False):
    record["semantic_sources"] = sources
    record["semantic_deferred"] = deferred
    record["semantic_digest"] = fingerprint([record["active_rubric"], sources, deferred])


def verify(record):
    sources = record["semantic_sources"]
    text = record["active_rubric"]
    deferred = record["semantic_deferred"]
    if deferred:
        valid = (not text and record["round"] in (1, 2)
                 and not record["teacher_rollouts"] and not record.get("teacher_rubric_hash"))
    else:
        valid = bool(text) and decision(text, sources) == "accepted"
    if not valid or fingerprint([text, sources, deferred]) != record["semantic_digest"]:
        raise ValueError("Invalid historical semantic evidence")
