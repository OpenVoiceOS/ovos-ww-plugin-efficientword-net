#!/usr/bin/env python3
"""Compare the tables and examples in README.md and docs/ with the source files.

Standard library only: the package is read as text and as an AST, never imported.
Exits 1 on a difference.
"""
import ast
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "ovos_ww_plugin_efficientword"
SOURCE = (PKG / "__init__.py").read_text()
TREE = ast.parse(SOURCE)
INFERENCE = (PKG / "inference.py").read_text()
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
PAGES = {p.relative_to(ROOT).as_posix(): p.read_text()
         for p in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]}
errors = []


def check(ok, message):
    if not ok:
        errors.append(message)


def rows(page, header):
    """Cells of each row of the table in `page` whose first header cell is `header`."""
    lines = PAGES[page].splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith(f"| {header} |")), None)
    if start is None:
        errors.append(f"{page}: no table with the header '{header}'")
        return []
    out = []
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        out.append([cell.strip() for cell in line.strip("|").split("|")])
    return out


def blocks(language):
    for page, text in PAGES.items():
        for body in re.findall(rf"^```{language}\n(.*?)^```", text, re.S | re.M):
            yield page, body


def constant(name, text):
    return re.search(rf"^{name} = (.+)$", text, re.M).group(1)


min_samples = int(constant("MIN_SAMPLES", SOURCE))
window_seconds = float(re.fullmatch(r"int\(([\d.]+) \* SAMPLE_RATE\)", constant("WINDOW_SAMPLES", INFERENCE)).group(1))
entry_point = next(iter(PROJECT["entry-points"]["opm.wake_word"]))

# config keys and defaults
config = {}
for node in ast.walk(TREE):
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get"
            and ast.unparse(node.func.value) == "self.config"):
        config[node.args[0].value] = node.args[1].value if len(node.args) > 1 else None
words = {"wakeword": "the hotword name, with `_` for spaces", "samples": "none",
         "reference_file": "none", "model": "the bundled quantized model"}
table = {row[0].strip("`"): row[1] for row in rows("README.md", "Key")}
check(set(table) == set(config), f"README.md keys {sorted(table)} != code keys {sorted(config)}")
for key, default in config.items():
    expected = words[key] if default is None else f"`{default}`"
    check(table.get(key) == expected, f"README.md default of {key}: {table.get(key)} != {expected}")
check('self.key_phrase.replace(" ", "_")' in SOURCE, "the default wake word name changed")
check("qint8" in constant("DEFAULT_MODEL", SOURCE), "the default model is not the quantized one")
print(f"compared {len(config)} config keys")

# bundled references
refs = {p.name.removesuffix("_ref.json"): len(json.loads(p.read_text())["embeddings"])
        for p in (PKG / "references").glob("*_ref.json")}
listed = {row[0].strip("`"): int(row[1]) for row in rows("docs/wake-words.md", "Reference name")}
check(listed == refs, f"docs/wake-words.md references {listed} != {refs}")
sentence = re.search(r"The bundled references are (.+)\.", PAGES["README.md"]).group(1)
check(sorted(re.findall(r"`(\w+)`", sentence)) == sorted(refs), "README.md list of bundled references")
check(f"It has {len(refs)} bundled references" in PAGES["README.md"], "README.md reference count")
print(f"compared {len(refs)} bundled references")

# mycroft.conf examples
count = 0
for page, body in blocks("json"):
    conf = json.loads(body)
    for name, entry in conf["hotwords"].items():
        count += 1
        check(entry["module"] == entry_point, f"{page}: module {entry['module']} != {entry_point}")
        unknown = set(entry) - set(config) - {"module", "listen", "active"}
        check(not unknown, f"{page}: unknown keys {unknown}")
        check(entry.get("active") or conf.get("listener", {}).get("wake_word") == name,
              f"{page}: the listener does not load '{name}'")
        if "samples" not in entry and "reference_file" not in entry:
            check(entry.get("wakeword", name) in refs, f"{page}: '{name}' has no reference")
        if isinstance(entry.get("samples"), list):
            check(len(entry["samples"]) >= min_samples, f"{page}: too few samples")
print(f"compared {count} hotword entries with entry point {entry_point}")
check(f"uv pip install --prerelease=allow {PROJECT['name']}" in PAGES["README.md"], "README.md install line")

# numbers
for page, text in PAGES.items():
    for match in re.finditer(r"(\d+) or more (?:WAV )?(?:recordings|`embeddings`)|"
                             r"at least (\d+) times|(?:fewer than|from) (\d+) (?:\w+ )?(?:recordings|embeddings)", text):
        number = int(next(g for g in match.groups() if g))
        check(number == min_samples, f"{page}: '{match.group(0)}' but MIN_SAMPLES is {min_samples}")
    for number in re.findall(r"(?:last|middle) ([\d.]+) s\b|`hop_seconds`[^|\n]*?(?:more than|to) ([\d.]+)", text):
        value = float(next(g for g in number if g))
        check(value == window_seconds, f"{page}: {value} s but the window is {window_seconds} s")

# error messages
messages = [row[0].strip("`") for row in rows("docs/wake-words.md", "Message contains")]
for message in messages:
    check(message in SOURCE, f"docs/wake-words.md: '{message}' is not in __init__.py")
print(f"compared {len(messages)} error messages")

# Python names
functions = {n.name: n for n in TREE.body if isinstance(n, ast.FunctionDef)}
engine = next(n for n in TREE.body if isinstance(n, ast.ClassDef) and n.name == "EfficientWordHotwordPlugin")
methods = {n.name: n for n in engine.body if isinstance(n, ast.FunctionDef)}
names = 0
for header, scope, skip in (("Member", methods, 1), ("Function", functions, 0)):
    for row in rows("docs/python.md", header):
        names += 1
        call = re.fullmatch(r"`(\w+)\((.*)\)`", row[0])
        if call:
            node = scope.get(call.group(1))
            args = [a for a in call.group(2).split(", ") if a]
            check(node is not None and [a.arg for a in node.args.args[skip:]] == args,
                  f"docs/python.md: signature {row[0]}")
        else:
            check(f"self.{row[0].strip('`')} = " in SOURCE, f"docs/python.md: no attribute {row[0]}")
defined = set(functions) | {engine.name}
for page, body in blocks("python"):
    for node in ast.walk(ast.parse(body)):
        if isinstance(node, ast.ImportFrom) and node.module == "ovos_ww_plugin_efficientword":
            missing = {a.name for a in node.names} - defined
            check(not missing, f"{page}: the package has no {missing}")
print(f"compared {names} Python names")

# example output
output = [body.strip() for page, body in blocks("text") if page == "README.md"]
asserted = re.search(r"assert hits == (\d+)", (ROOT / "test" / "test_e2e.py").read_text()).group(1)
check(output == [asserted], f"README.md output {output} != test assertion {asserted}")

# page list
linked = set(re.findall(r"\]\(([\w-]+\.md)\)", PAGES["docs/index.md"]))
pages = {p.split("/")[1] for p in PAGES if p.startswith("docs/")} - {"index.md"}
check(linked == pages, f"docs/index.md links {sorted(linked)} != pages {sorted(pages)}")
print(f"compared {len(pages)} pages with the index")

for error in errors:
    print(f"DIFF: {error}")
print(f"differences: {len(errors)}")
sys.exit(1 if errors else 0)
