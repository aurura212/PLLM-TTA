"""Conservative scope checks for transferable user evidence."""
from __future__ import annotations

import hashlib
import re

QUOTE = re.compile(r'''"([^"\n]+)"|“([^”\n]+)”|(?<!\w)'([^'\n]+)'(?!\w)''')
EXAMPLE = re.compile(r"\b(?:for example|for instance|e\.g\.|such as)\s*[:,]?\s*[^.;\n]+", re.I)
GLOBAL = re.compile(r"\b(?:always|in general|from now on|every (?:answer|response)|all (?:answers|responses)|going forward)\b", re.I)
NUMBER = re.compile(r"\b(?:\d+(?:[–-]\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|single)\b", re.I)
FORM = re.compile(r"\b(?:bullets?|bulleted|lists?|tables?|charts?|diagrams?|headings?|paragraphs?|greetings?|signatures?|json|markdown|csv|prose|poems?|letters?|essays?|stories|story|scripts?|dialogue)\b", re.I)
STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "as", "is", "are", "was", "were", "be", "been", "being", "it",
    "its", "this", "that", "these", "those", "from", "into", "about", "than",
    "then", "so", "if", "not", "no", "can", "will", "should", "would", "could",
    "may", "might", "do", "does", "did", "have", "has", "had", "more", "most",
    "very", "just", "also", "too",
})


def words(text):
    return re.findall(r"\w+", text.lower())


def pairs(text):
    tokens = words(text)
    return set(zip(tokens, tokens[1:]))


def content_pairs(text):
    return {(a, b) for a, b in pairs(text) if a not in STOPWORDS and b not in STOPWORDS}


def constraints(text):
    # Bind quantities to their unit so a supported word limit cannot authorize a sentence count.
    values = set()
    for match in NUMBER.finditer(text):
        after = words(text[match.end():])
        unit = after[0].rstrip("s") if after else ""
        values.add((match.group().lower(), unit))
    return values


def supported(rule, source, axes):
    return (constraints(rule) <= constraints(source)
            and {x.lower().rstrip("s") for x in FORM.findall(rule)}
            <= {x.lower().rstrip("s") for x in FORM.findall(source)}
            and set(axes(rule)) <= set(axes(source)))


def filter_pairs(raw, query, answer, feedback, supports, axes):
    quoted = [m.group() for m in QUOTE.finditer(feedback)]
    clean = EXAMPLE.sub(" ", QUOTE.sub(" ", feedback))
    examples = pairs(" ".join(quoted + EXAMPLE.findall(feedback)))
    local = content_pairs(query) | (content_pairs(answer) - content_pairs(clean))
    qid = hashlib.sha256(" ".join(words(query)).encode()).hexdigest()
    accepted, audit = [], []
    for rule, evidence in raw:
        text = rule + " " + evidence
        reason = ""
        if pairs(text) & examples or QUOTE.search(rule):
            reason = "quoted_example"
        elif content_pairs(text) & local and not GLOBAL.search(clean):
            reason = "source_fragment"
        elif not supported(text, clean, axes):
            reason = "unsupported"
        elif not (set(words(text)) & set(words(clean)) or axes(text)):
            reason = "no_evidence"
        keys = [str((number, unit, tuple(sorted(axes(rule))))) for number, unit in constraints(text)]
        if not reason:
            for key in keys:
                ids = supports.setdefault(key, [])
                if qid not in ids:
                    ids.append(qid)
            if keys and not GLOBAL.search(clean) and any(len(supports[k]) < 2 for k in keys):
                reason = "local_quantity"
        audit.append(dict(rule=rule, evidence=evidence, query_hash=qid,
                          support=min((len(supports.get(k, [])) for k in keys), default=1),
                          reason=reason or "accepted"))
        if not reason:
            accepted.append((rule, evidence))
    return accepted, audit
