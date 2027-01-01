"""Build paper/main_standalone.tex (one file: numbers, tables and bibliography inlined) and
../qml-trust-overleaf.zip (that file as main.tex + figs/). Run after tables.py / figures.py:
    cd paper && python make_standalone.py
Requires tectonic. Checks that the standalone PDF has the same text as main.pdf."""
import os
import re
import shutil
import subprocess
import tempfile
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
tmp = tempfile.mkdtemp()
subprocess.run(["tectonic", "--keep-intermediates", "-o", tmp, "main.tex"], check=True, capture_output=True)
shutil.copy(os.path.join(tmp, "main.pdf"), "main.pdf")

t = open("main.tex").read()


def inline(m):
    f = m.group(1) if m.group(1).endswith(".tex") else m.group(1) + ".tex"
    return f"% ---- inlined from {f} ----\n" + open(f).read().rstrip() + f"\n% ---- end {f} ----\n"


t = re.sub(r"\\input\{([^}]+)\}", inline, t)
bbl = open(os.path.join(tmp, "main.bbl")).read()
t = re.sub(r"\\bibliographystyle\{plainnat\}\s*\n\\bibliography\{refs\}",
           lambda m: "% ---- bibliography inlined from main.bbl (generated from refs.bib) ----\n" + bbl.rstrip() + "\n", t)
assert "\\input{" not in t and "\\bibliography{" not in t
hdr = ("% Single-file version of main.tex: numbers.tex, the tables and the bibliography are inlined.\n"
       "% Needs only this file plus figs/*.pdf. Regenerate with make_standalone.py after any change.\n")
open("main_standalone.tex", "w").write(hdr + t)

tmp2 = tempfile.mkdtemp()
subprocess.run(["tectonic", "-o", tmp2, "main_standalone.tex"], check=True, capture_output=True)
import fitz  # PyMuPDF
a, b = fitz.open("main.pdf"), fitz.open(os.path.join(tmp2, "main_standalone.pdf"))
assert len(a) == len(b) and all(a[i].get_text() == b[i].get_text() for i in range(len(a))), "standalone differs"

z = os.path.join(HERE, "..", "qml-trust-overleaf.zip")
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.write("main_standalone.tex", "main.tex")
    for f in sorted(os.listdir("figs")):
        if f.endswith(".pdf"):
            zf.write(os.path.join("figs", f), f"figs/{f}")
print(f"ok: {len(a)} pages, main_standalone.tex identical in text, wrote {os.path.normpath(z)}")
