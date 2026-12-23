PAPER = paper

.PHONY: all clean

all: $(PAPER).pdf

# The bibliography is in paper.tex, so there is no bibtex step. The figure is a copy of
# ../analysis/figures/fig_sign.pdf, which ../analysis/make_figure_sign.py draws.
$(PAPER).pdf: $(PAPER).tex figures/fig_sign.pdf
	pdflatex -interaction=nonstopmode $(PAPER).tex
	pdflatex -interaction=nonstopmode $(PAPER).tex
	pdflatex -interaction=nonstopmode $(PAPER).tex

clean:
	rm -f $(PAPER).aux $(PAPER).log $(PAPER).out $(PAPER).synctex.gz
