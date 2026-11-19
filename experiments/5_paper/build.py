"""Regenerate the paper's figures, tables and quoted numbers from $CWM_OUTPUTS into $CWM_OUTPUTS/paper and, given the
LaTeX source of the paper ($CWM_PAPER, a folder with main.tex; not part of this repository), put the tables into it.

    python experiments/5_paper/build.py           # run the scripts, update the tables of main.tex
    python experiments/5_paper/build.py --check   # run the scripts, list the tables that differ from main.tex (exit 1)
    python experiments/5_paper/build.py --pdf     # also compile main.tex (pdflatex, bibtex) into $CWM_OUTPUTS/paper/pdf

$CWM_OUTPUTS/paper/tables/<name>.tex holds the tabular environments of the table labelled tab:<name>; they replace, in
order, the tabulars of that table in main.tex, whose captions are kept. Tables are compared with whitespace
normalized, and only a table whose content differs is rewritten. A script whose inputs are missing is skipped, and
only the tables written by this run are compared. Fig. 5 is made separately (experiments/5_paper/environments.py).
"""
import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from cwm import registry  # noqa: E402
from style import SKIPPED  # noqa: E402

SCRIPTS = ["results.py", "history.py", "screens.py", "planning.py", "boat.py", "conditional_mean.py"]
TABLES = registry.OUT / "paper" / "tables"
PAPER = Path(os.environ.get("CWM_PAPER", registry.REPO / "assets" / "paper" / "latex"))
TABULAR = re.compile(r"\\begin\{tabular\}.*?\\end\{tabular\}", re.S)


def merge(tex, name, generated):
    """main.tex with the tabulars of tab:<name> replaced by ``generated``, and whether any of them differed."""
    at = tex.index(f"\\label{{tab:{name}}}")
    old = list(TABULAR.finditer(tex, tex.rindex("\\begin{table}", 0, at), tex.index("\\end{table}", at)))
    if len(old) != len(generated):
        sys.exit(f"tab:{name}: {len(generated)} generated tabulars, {len(old)} in main.tex")
    changed = False
    for m, new in reversed(list(zip(old, generated))):
        if " ".join(m.group(0).split()) != " ".join(new.split()):
            tex, changed = tex[:m.start()] + new + tex[m.end():], True
    return tex, changed


def compile_pdf():
    out = registry.OUT / "paper" / "pdf"
    out.mkdir(parents=True, exist_ok=True)
    latex = ["pdflatex", "-interaction=nonstopmode", f"-output-directory={out}", "main.tex"]
    quiet = dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(latex, cwd=PAPER, **quiet)
    subprocess.run(["bibtex", "main"], cwd=out, env=dict(os.environ, BIBINPUTS=f"{PAPER}{os.pathsep}"), **quiet)
    for _ in range(2):
        subprocess.run(latex, cwd=PAPER, **quiet)
    log = (out / "main.log").read_text(errors="ignore")
    errors = sum(line.startswith("!") for line in log.splitlines())
    undefined = len(re.findall(r"(?:Reference|Citation) .* undefined", log))
    pages = re.search(r"Output written on .*?\((\d+) pages", log, re.S)
    print(f"{out / 'main.pdf'}: {pages.group(1) if pages else '?'} pages, {errors} errors, "
          f"{undefined} undefined references")
    return errors == 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true", help="list the tables that differ; leave main.tex unchanged")
    p.add_argument("--pdf", action="store_true", help="compile the paper after updating its tables")
    a = p.parse_args()
    env = dict(os.environ, MPLBACKEND="Agg",
               PYTHONPATH=os.pathsep.join([str(HERE.parents[1]), os.environ.get("PYTHONPATH", "")]))
    stamp = lambda: {t: t.stat().st_mtime_ns for t in TABLES.glob("*.tex")}
    before, skipped = stamp(), []
    for script in SCRIPTS:
        print(script, flush=True)
        status = subprocess.run([sys.executable, str(HERE / script)], env=env).returncode
        if status == SKIPPED:
            skipped.append(script)
        elif status:
            sys.exit(f"{script} failed (exit status {status})")
    print("skipped for missing inputs:", ", ".join(skipped) or "none")
    if not (PAPER / "main.tex").exists():
        print(f"outputs in {registry.OUT / 'paper'}; set CWM_PAPER to a folder with main.tex to update its tables")
        sys.exit(0)
    tex = original = (PAPER / "main.tex").read_text()
    tables, differ = sorted(p for p, t in stamp().items() if before.get(p) != t), []
    for path in tables:
        tex, changed = merge(tex, path.stem, TABULAR.findall(path.read_text()))
        differ += [f"tab:{path.stem}"] * changed
    print(f"{len(tables)} tables; differing from main.tex:", ", ".join(differ) or "none")
    if a.check:
        sys.exit(1 if differ else 0)
    if tex != original:
        (PAPER / "main.tex").write_text(tex)
    if a.pdf and not compile_pdf():
        sys.exit(1)
