# Search-Eat 07 LaTeX Paper

This directory contains the English-only paper sources for Search-Eat 07.
The manuscript itself is written in LaTeX; this README documents file roles,
build inputs and outputs, writing boundaries, and rollback.

## Files

- `main.tex`: the single compilation entry point. It defines the document
  class, shared macros, title, and abstract, and includes the current sections.
- `problem_statement.tex`: the problem objective, information boundary,
  compact formal formulation, assumptions, and claim boundary. It deliberately
  excludes execution details.
- `method.tex`: the staged observation-driven method, including scene-belief
  construction, target and workspace NBV, clearing selection, push/relocation
  execution, post-action rescanning, grasp preflight, and termination.
- `related_work.tex`: the manuscript's background and related-work section,
  covering active perception, observed geometry, grasp generation, and
  interactive manipulation in clutter.
- `references.bib`: the verified BibTeX source shared with the Chinese backup.
- `.gitignore`: excludes local LaTeX build products, including `main.pdf`.

Future manuscript sections should be stored in separate English `.tex` files
and included only from `main.tex`. Do not add another compilation entry point.

## Input Requirements

- A LaTeX distribution with `article`, `amsmath`, `amssymb`, `geometry`,
  `enumitem`, `booktabs`, `hyperref`, and `xurl`.
- `latexmk` with pdfLaTeX, or `pdflatex` invoked directly.
- The UTF-8 `.tex` files in this directory.
- BibTeX and the verified `references.bib` database in this directory.

The manuscript must remain English-only, including titles, captions, comments,
table headings, figure labels, appendices, and supplementary text.

## Output

A successful build produces:

```text
docs/paper/main.pdf
```

Files such as `.aux`, `.log`, `.out`, `.toc`, `.fls`, and `.fdb_latexmk` are
temporary build products and are not manuscript sources.

## Build

Recommended:

```bash
cd /path/to/search-eat/07/docs/paper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

Without `latexmk`:

```bash
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

The bibliography is built automatically by `latexmk`. When invoking tools
manually, run pdfLaTeX, BibTeX, and then pdfLaTeX twice:

```bash
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

## Verified Build

On 2026-07-28, the current source was built with `latexmk 4.83`, pdfTeX from
TeX Live 2023, and BibTeX. The result is a 10-page A4 PDF with all 10
bibliography entries resolved. The final log contains no LaTeX errors,
undefined citations, overfull boxes, or underfull boxes.

## Writing Boundary

- Search-Eat 07 uses an observation-limited, heuristic closed-loop nominal
  controller and a separately disclosed simulator-only privileged safety
  shield; it is not a reinforcement-learning result or a completely
  privilege-free execution stack.
- Hidden MuJoCo object poses are excluded from online planning.
- MuJoCo contact identity may only trigger a generic safety abort and guarded
  retreat. It cannot select nominal actions, while `mj_contactForce()` remains
  restricted to video and offline audit.
- Hypotheses must not be rewritten as confirmed performance results before the
  planned batch evaluation is complete.
- Keep implementation-audit notes in this README or project documentation,
  not in manuscript prose. Related-work comparisons must accurately describe
  which external components the evaluated path uses.
- Internal experiment identifiers such as `01`--`08` remain repository
  metadata and must not appear as the method name in rendered manuscript text.
  Use neutral scholarly terms such as "the proposed system" or "the proposed
  method."
- Keep the problem statement limited to what is solved, what information is
  allowed, what constitutes success, and which assumptions and claims apply.
  Algorithm and execution mechanisms belong in `method.tex`; machine-local
  dependencies and JSON contracts belong in project documentation.

## Rollback

The previous Chinese LaTeX revision is preserved under:

```text
recycle/paper_chinese_latex_20260724/
```

The earlier Markdown draft is preserved under:

```text
recycle/paper_latex_migration_20260724/PAPER_PROBLEM_STATEMENT_ZH.md
```

To roll back the entire citation-list addition, remove `related_work.tex`
and `references.bib`, then remove the `\input{related_work}`,
`\bibliographystyle{plain}`, and `\bibliography{references}` lines from
`main.tex`. The problem statement itself was not changed by this addition.

The former citation-scope wording is preserved for rollback at:

```text
recycle/paper_related_work_preacademic_revision_20260724/reference_scope_en.tex
```

To roll back without deleting the English revision, move the current paper
directory into a new recycle bundle and restore the archived files:

```bash
cd /path/to/search-eat/07
mkdir -p recycle/paper_english_rollback_20260724
mv docs/paper recycle/paper_english_rollback_20260724/
mkdir -p docs/paper
mv recycle/paper_chinese_latex_20260724/main.tex docs/paper/
mv recycle/paper_chinese_latex_20260724/problem_statement.tex docs/paper/
mv recycle/paper_chinese_latex_20260724/README.md docs/paper/
```
