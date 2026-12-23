"""Paired statistics for M1b0."""

from pref_sdpo.blind_eval import (
    OUT,
    SRC,
    validate,
    digest,
    write,
    TAGS,
    PREFERENCE_ATTRIBUTES,
)
import json
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr


def rm(g, s, m, tok):
    p = SRC / g / ("hs2_" + s) / m / "seed_42"
    rows = list(map(json.loads, (p / "eval_generations.jsonl").open()))
    msgs = [
        [
            dict(role="user", content=r["query"] + " " + PREFERENCE_ATTRIBUTES[s]),
            dict(role="assistant", content=r["response"]),
        ]
        for r in rows
    ]
    scores = []
    for i in range(0, 200, 64):
        key = digest(msgs[i : i + 64])
        (f,) = (p / ".score").glob("*/" + key + ".json")
        scores += json.loads(f.read_text())
    lengths = [
        len(x)
        for x in tok(
            [
                tok.apply_chat_template(a, tokenize=False, add_generation_prompt=False)
                for a in msgs
            ]
        )["input_ids"]
    ]
    a = np.array(
        [
            [100 * v, len(r["response"]), int(r["eos_stopped"]), int(l > 1024)]
            for v, r, l in zip(scores, rows, lengths)
        ]
    )
    assert (
        len(a) == 200
        and round(float(a[:, 0].mean()), 2)
        == json.loads((p / "eval_summary.json").read_text())["metrics"]["armorm_if_100"]
    )
    return a


def metrics(a):
    q = a[:, :3]
    return np.column_stack(
        [a, *[(q >= t).all(1) for t in [4, 3.5, 4.5]], q.min(1), abs(q[:, 1] - q[:, 2])]
    )


def unpack(x, k):
    a = x[k]
    return a["scores"] + [int(t in a["errors"]) for t in TAGS] + [int(a["uncertain"])]


def tokenizer():
    from transformers import PreTrainedTokenizerFast
    from pathlib import Path

    root = Path("../LLM/ArmoRM-Llama3-8B-v0.1")
    return PreTrainedTokenizerFast(
        tokenizer_file=str(root / "tokenizer.json"),
        chat_template=json.loads((root / "tokenizer_config.json").read_text())[
            "chat_template"
        ],
    )


def report(pairs):
    tok = tokenizer()
    names = (
        ["quality", "style", "brief", "natural", "overall"]
        + TAGS
        + [
            "uncertain",
            "JSR",
            "JSR35",
            "JSR45",
            "weak",
            "gap",
            "RM",
            "chars",
            "EOS",
            "RMcut",
        ]
    )
    scores = defaultdict(list)
    by = defaultdict(list)
    raw = []
    for (g, s, m, i, j), k, b in pairs:
        x = validate(json.loads((OUT / k).read_text()))
        w = {"A": 1, "tie": 0.5, "B": 0}[x["winner"]] if b["A"] != b["B"] else 0.5
        by[g, s, m, i].append(
            (1 - w if j else w, w, unpack(x, "AB"[j]), unpack(x, "BA"[j]))
        )
        raw.append(
            dict(
                group=g,
                stream=s,
                baseline=m,
                index=i,
                reversed=j,
                response=b,
                verdict=x,
            )
        )
    assert len(by) == 1600 and all(len(v) == 2 for v in by.values())
    write(OUT / "cases.json", raw)
    ix = np.random.default_rng(20261222).integers(0, 200, (20000, 200))

    def ci(a):
        return [float(a.mean()), *np.quantile(a[ix].mean(1), [0.025, 0.975]).tolist()]

    def corr(a, b):
        return float(spearmanr(a, b).statistic) if np.ptp(a) and np.ptp(b) else None

    def summary(a):
        return dict(
            mean=dict(zip(names, a.mean(0).tolist())),
            rho_rm={n: corr(a[:, -4], a[:, i]) for i, n in enumerate(names)},
        )

    out = {}
    tab = [
        "# M1b-0",
        "Seed 42 · 200 questions · exploratory only. Positive differences favor Pref-SDPO.",
        "|group|stream|baseline|win % [95% CI]|JSR Δ pp [95% CI]|quality Δ|style Δ|brevity Δ|reverse %|A %|flag|",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    def show(v):
        return "%.1f [%.1f, %.1f]" % tuple(100 * np.array(v))

    for g, s, m in sorted(set(k[:3] for k in by)):
        v = [by[g, s, m, i] for i in range(200)]
        w, a, left, right = [
            np.array([[r[j] for r in item] for item in v]) for j in range(4)
        ]
        l, r = left.mean(1), right.mean(1)
        scores[g, s, "pref_sdpo"].append(l)
        scores[g, s, m].append(r)
        x, y = metrics(l), metrics(r)
        u = rm(g, s, "pref_sdpo", tok)
        z = rm(g, s, m, tok)
        diff = u - z
        mask = (u[:, -1] + z[:, -1]) == 0
        win = w.mean(1)
        scores[g, "2D", m].append(np.column_stack([win, x - y]))
        rev = float((np.ptp(w, axis=1) == 1).mean())
        pos = float(a[a != 0.5].mean()) if (a != 0.5).any() else 0.5
        c = ci(win)
        d = ci((x - y)[:, 14])
        flag = rev > 0.15 or abs(pos - 0.5) > 0.10
        rank = np.sign(diff[:, 0]) * np.sign(win - 0.5)
        out["/".join([g, s, m])] = dict(
            win=c,
            jsr=d,
            reverse=rev,
            A=pos,
            risk=flag,
            agreement=float((rank > 0).mean()),
            opposite=float((rank < 0).mean()),
            ties=float((rank == 0).mean()),
            rm_no_cut=float(diff[mask, 0].mean()),
            win_no_cut=float(win[mask].mean()),
            rm_delta_rho=[
                corr(diff[:, 0], t) for t in [diff[:, 1], diff[:, 2], (x - y)[:, 8]]
            ],
            votes={str(t): int((win == t).sum()) for t in [0, 0.25, 0.5, 0.75, 1]},
            delta={n: ci(t) for n, t in zip(names, (x - y).T)},
        )
        tab.append(
            f"|{g}|{s}|{m}|{show(c)}|{show(d)}|"
            + "|".join("%.2f" % t for t in (x - y).mean(0)[:3])
            + f"|{rev * 100:.1f}|{pos * 100:.1f}|{flag}|"
        )
    arrays = {}
    for (g, s, m), ls in scores.items():
        a = np.mean(ls, 0)
        if s == "2D":
            out[g + "/2D/" + m] = dict(win=ci(a[:, 0]), jsr=ci(a[:, 15]))
        else:
            arrays[g, s, m] = np.column_stack([metrics(a), rm(g, s, m, tok)])
    for (g, s, m), a in list(arrays.items()):
        if s == "creative_concise":
            arrays[g, "2D", m] = (a + arrays[g, "formal_concise", m]) / 2
    write(OUT / "methods.json", {"/".join(k): summary(a) for k, a in arrays.items()})
    write(OUT / "paired.json", out)
    (OUT / "report.md").write_text("\n".join(tab) + "\n")
    print("\n".join(tab))
    charts(out, arrays, names, raw)


def charts(out, arrays, names, raw):
    from html import escape

    blocks = [
        '<meta charset="utf-8"><title>M1b-0</title><style>body{font:15px system-ui;max-width:1200px;margin:3em auto;color:#15324a}td,th{padding:7px;text-align:right}td:first-child{text-align:left}details{padding:12px}pre{white-space:pre-wrap}</style><h1>M1b-0 · 复合偏好盲评</h1><p>Seed 42 · 开发集 200 题 · 深色表示数值较大。差值为 Pref-SDPO 减去对手。</p>'
    ]

    def plot(title, labels, items, scale):
        blocks.append(
            "<h2>"
            + title
            + "</h2><table><tr><th>组别</th>"
            + "".join("<th>" + l + "</th>" for l in labels)
            + "</tr>"
        )
        for key, values in items:
            cells = []
            for v in values:
                rgb = "18,150,133" if v >= 0 else "204,94,64"
                cells.append(
                    f'<td style="background:rgba({rgb},{min(0.85, abs(v) / scale)})">{v:.2f}</td>'
                )
            blocks.append("<tr><td>" + key + "</td>" + "".join(cells) + "</tr>")
        blocks.append("</table>")

    comp = [(k, v) for k, v in out.items() if "delta" in v]
    plot(
        "评分差值",
        names[:5],
        [(k, [v["delta"][n][0] for n in names[:5]]) for k, v in comp],
        1,
    )
    plot(
        "胜率及题间区间 (%)",
        ["胜率", "下界", "上界", "反转率"],
        [(k, [100 * t for t in v["win"] + [v["reverse"]]]) for k, v in comp],
        100,
    )
    plot(
        "错误率 (%)",
        [str(i + 1) for i in range(8)],
        [
            ("/".join(k), a.mean(0)[5:13] * 100)
            for k, a in arrays.items()
            if k[1] != "2D"
        ],
        60,
    )
    blocks.append(
        "<p>" + ", ".join(str(i + 1) + " " + t for i, t in enumerate(TAGS)) + "</p>"
    )
    plot(
        "与 ArmoRM 排序关系 (%)",
        ["同向", "反向", "至少一方平局"],
        [(k, [v[t] * 100 for t in ("agreement", "opposite", "ties")]) for k, v in comp],
        100,
    )
    blocks.append("<h2>匿名案例 · 每种配对首题首次展示</h2>")
    for x in raw[::400]:
        blocks.append(
            "<details><summary>"
            + x["group"]
            + " "
            + x["stream"]
            + "</summary><pre>"
            + escape(
                json.dumps([x["response"], x["verdict"]], ensure_ascii=False, indent=2)
            )
            + "</pre></details>"
        )
    (OUT / "report.html").write_text("\n".join(blocks))
