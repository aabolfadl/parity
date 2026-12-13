# The paper

*Is the Model You Serve the Model You Validated? Decision-Level Differential Testing of Model
Serving on Kubeflow* (IEEE two-column, `main.tex` and `refs.bib`).

Draw the figures from the results, then build:

```bash
uv run python paper/figures.py      # paper/figures/*.pdf
cd paper && latexmk -pdf main.tex   # paper/main.pdf
```

Figure 1 reads one served run and its reference from `artifacts/` (`parity corpus build`,
`parity reference`, `parity isvc`); figures 3 and 4 read only the committed results in
`results/rq3/` and `results/rq4/`. Every number in the text and tables comes from `results/`.

`IEEEtran.cls` and `IEEEtran.bst` are the unmodified CTAN release (V1.8b), here so the paper builds
without TeX Live's `publishers` collection.

The arXiv source (arXiv runs no BibTeX, so it takes the `.bbl`):

```bash
cd paper && latexmk -pdf main.tex
tar czf arxiv.tar.gz main.tex main.bbl IEEEtran.cls figures/*.pdf
```
