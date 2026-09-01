# Search-Eat 07 LaTeX Paper

This directory contains the English-only paper sources for Search-Eat 07.
The manuscript itself is written in LaTeX; this README documents file roles,
build inputs and outputs, writing boundaries, and rollback.

## Files

- `main.tex`: the single two-column compilation entry point. It defines the
  document class, shared macros, title, and abstract, and includes the current
  sections.
- `introduction.tex`: motivates observation-driven target grasping under
  occlusion, identifies the gap between active perception, grasp generation,
  and interactive clearing, and summarizes the proposed closed-loop
  architecture and methodological contributions without premature performance
  claims.
- `problem_statement.tex`: a compact statement of available information,
  assumptions, admissible actions, and the target problem. It deliberately
  excludes execution details, research questions, and claim-management notes.
- `method.tex`: a structural description of the closed-loop method, covering
  active perception, scene representation, direct-grasp assessment,
  target-centered clearing, reobservation, and termination. Figure 1 presents
  the workflow as a single-column TikZ overview compatible with two-column
  paper templates and is fixed after the Method introduction so it cannot float
  above the section heading.
- `experimental_setup.tex`: describes the MuJoCo platform, implemented Easy
  and Medium occlusion benchmarks, reproducible scene randomization, and the
  metrics produced by the current end-to-end evaluator.
- `related_work.tex`: the manuscript's background and related-work section,
  covering active perception, observed geometry, grasp generation, and
  interactive manipulation in clutter.
- `references.bib`: the verified BibTeX source shared with the Chinese backup.
- `.gitignore`: excludes local LaTeX build products, including `main.pdf`.

Future manuscript sections should be stored in separate English `.tex` files
and included only from `main.tex`. Do not add another compilation entry point.

## Input Requirements

- A LaTeX distribution with `article`, `amsmath`, `amssymb`, `geometry`,
  `enumitem`, `booktabs`, `float`, `tikz`, `hyperref`, and `xurl`.
- `latexmk` with pdfLaTeX, or `pdflatex` invoked directly.
- The UTF-8 `.tex` files in this directory.
- BibTeX and the verified `references.bib` database in this directory.

The manuscript must remain English-only, including titles, captions, table
headings, figure labels, appendices, and supplementary text. Source-only review
comments may be retained when explicitly requested; general file contracts and
build notes belong in this README.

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

On 2026-08-10, the current source was built with `latexmk 4.83`, pdfTeX from
TeX Live 2023, and BibTeX. The result is a 7-page two-column A4 PDF with all 10
bibliography entries resolved. The final log contains no LaTeX errors,
undefined citations, or overfull boxes; non-fatal underfull-box warnings remain.

## Writing Boundary

- Search-Eat 07 uses an observation-limited, heuristic closed-loop nominal
  controller and a separately disclosed simulator-only privileged push
  feedback adapter; it is not a reinforcement-learning result or a completely
  privilege-free execution stack.
- Hidden MuJoCo object poses remain excluded from view, blocker, face,
  direction, and distance planning. After a push is selected, the current
  simulator adapter may use the selected blocker's contact identity, normal
  force, and displacement to regulate that execution.
- Set `CLUTTER_PUSH_FEEDBACK_MODE = "observable_effort"` to restore the
  retained current-residual execution adapter for comparison.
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
- While the study is in progress, keep `method.tex` at the architectural level.
  Add fixed scoring functions, thresholds, controller parameters, and detailed
  execution procedures only after the corresponding design and evaluation
  protocol have stabilized.

## Rollback

To remove the rewritten Introduction without affecting the other manuscript
sections, delete `introduction.tex` and remove `\input{introduction}` from
`main.tex`. Apply the corresponding two changes in `../paper_zh_backup/` to
keep the English and Chinese structures aligned.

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

The longer pre-condensation problem statement is preserved at:

```text
recycle/paper_problem_statement_full_20260731/problem_statement_en.tex
```

The source revision immediately before Figure 1 was added is preserved at:

```text
recycle/paper_workflow_figure_preadd_20260804/
```

The detailed sequential Method that preceded the architectural revision is
preserved at:

```text
recycle/paper_method_detailed_preoverview_20260804/
```

The cross-column workflow figure that preceded the single-column revision is
preserved at:

```text
recycle/paper_method_pre_column_figure_20260804/
```

The TikZ-based single-column workflow that preceded the dependency-free
revision is preserved at:

```text
recycle/paper_method_tikz_preportable_20260804/
```

The dependency-free workflow that preceded restoration of TikZ is preserved
at:

```text
recycle/paper_method_portable_pre_tikz_restore_20260804/
```

The single-column main-file class lines that preceded restoration of the
two-column layout are preserved at:

```text
recycle/paper_main_single_column_pre_twocolumn_20260804/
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
