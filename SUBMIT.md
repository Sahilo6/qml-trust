# Submission checklist (you run these steps)

## Before anything
- [ ] Fill `EMAIL-TODO` in paper/main.tex (line ~19). Decide on a faculty co-author.
- [ ] Rewrite the Introduction and Discussion in your own words (marked `%%DRAFT`). Keep the macros, never type numbers.
- [ ] Read every claim in Results against results/results.json once yourself.
- [ ] Confirm the AI-use sentence in Acknowledgements.

## 1. Code release (GitHub, public)
```bash
cd ~/Desktop/PROJECTS/qml-trust
DEVELOPER_DIR=/Library/Developer/CommandLineTools git init
DEVELOPER_DIR=/Library/Developer/CommandLineTools git add -A
DEVELOPER_DIR=/Library/Developer/CommandLineTools git commit -m "qml-trust: code, results and paper"
gh repo create Sahilo6/qml-trust --public --source=. --push
```

## 2. arXiv (free, needs endorsement for first submission)
- Primary category: quant-ph. Cross-list: cs.LG, stat.ML.
- Ask your faculty contact for an endorsement in quant-ph (arXiv emails you an endorsement code to forward).
- Upload `qml-trust-overleaf.zip`'s contents or build the single-file version: `paper/main_standalone.tex`
  + `paper/figs/*.pdf` is all arXiv needs (bibliography and numbers are inlined).

## 3. Zenodo DOI for the code (free)
- zenodo.org -> link GitHub -> enable qml-trust -> create a GitHub release v1.0 -> DOI appears.

## 4. Peer review, free: TMLR
- openreview.net/group?id=TMLR. No fees. Needs the TMLR LaTeX template and an ANONYMISED PDF
  (remove name, GitHub link, acknowledgements; say "code will be released").
- Review takes about 2-4 months. CV line meanwhile: "arXiv preprint, under review at TMLR".

## 5. Hardware follow-up (makes v2 much stronger, all optional)
- Free real-hardware run on IBM: see hardware/README.md, Tier 1. Month 1 calibrate (~3-4 of your 10 free
  minutes), month 2 deploy. Put the result in an arXiv v2 (free; v1 stays citable).
- Optical bench from Amazon parts: hardware/README.md, Tier 2. Good demo for MEXT/MS interviews. Always call
  it a classical emulation of one qubit.
