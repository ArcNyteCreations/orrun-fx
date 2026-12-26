"""Score qwen.json against pictures.json by the pass mark written before the run. usage: score.py qwen.json"""
import json, re, sys
from pathlib import Path

LEN = ["waist", "hip", "thigh", "knee", "calf", "ankle"]
SLEEVE = ["none", "short", "elbow", "long"]


def near(value, wanted, scale):
    return value in scale and any(abs(scale.index(value) - scale.index(w)) <= 1 for w in wanted)


def judge(pieces, e):
    by = {p.get("kind"): p for p in pieces}
    wrong = []
    top, skirt = by.get("top"), by.get("skirt")
    if "gown" in e:  # a long top, or a top plus a long skirt
        if not top:
            wrong.append("no top")
        hem = (skirt or top or {}).get("length")
        if not near(hem, e["gown"], LEN):
            wrong.append(f"gown hem {hem}")
        if "pants" in by:
            wrong.append("invented pants")
    else:
        for kind in ("top", "skirt", "pants"):
            want = e.get(kind)
            if want and kind not in by:
                wrong.append(f"no {kind}")
            elif not want and kind in by:
                wrong.append(f"invented {kind}")
            elif want and kind != "pants" and not near(by[kind].get("length"), want, LEN):  # the mark sets no trouser length
                wrong.append(f"{kind} length {by[kind].get('length')}")
    if top and not near(top.get("sleeves"), e["sleeves"], SLEEVE):
        wrong.append(f"sleeves {top.get('sleeves')}")
    for kind in ("cape", "belt"):
        if e[kind] == "yes" and kind not in by:
            wrong.append(f"no {kind}")
        if e[kind] == "no" and kind in by:
            wrong.append(f"invented {kind}")
    return wrong


def main():
    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    pictures = json.loads((Path(__file__).parent / "pictures.json").read_text(encoding="utf-8"))
    for name, m in data["models"].items():
        passed = 0
        print(f"== {name}: load {m['load_s']} s, peak {m['peak_gb']} GB")
        for p in pictures:
            a = m["answers"].get(p["id"])
            if a is None:
                print(p["id"], "not run")
                continue
            try:
                pieces = json.loads(re.search(r"\{.*\}", a["text"], re.S).group(0))["pieces"]
                wrong = judge(pieces, p["expected"])
            except Exception as ex:
                wrong = [f"unreadable answer ({type(ex).__name__})"]
            passed += not wrong
            print(p["id"], "PASS" if not wrong else "FAIL", p["description"], "|", "; ".join(wrong), "|", a["seconds"], "s")
        print(f"passed {passed} of {len(m['answers'])}")


if __name__ == "__main__":
    main()
