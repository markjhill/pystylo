# GUI

An ipywidgets control panel for running the common analyses inside a Jupyter or Colab
notebook, in place of stylo's Tcl/Tk dialogs.

!!! note "R stylo reference"
    `?gui.stylo`, `?gui.classify`, `?gui.oppose`.

## `gui()` / `build_gui()`

```python
import pystylo
pystylo.gui()   # display the control panel in a notebook
```

`build_gui()` returns the widget without displaying it (for embedding). The panel
exposes corpus selection, feature/MFW/culling/distance settings, and the analysis
types — cluster analysis, PCA, MDS, bootstrap consensus tree, and cross-validation
(with a classifier dropdown: delta / knn / svm / naivebayes / nsc).

Requires the GUI extra:

```bash
pip install -e ".[gui]"
```

!!! info "Scope"
    pystylo provides a single combined panel rather than stylo's three separate GUIs.
    `gui.oppose` is not yet reproduced as a dedicated panel; call
    [`oppose`](contrastive.md) directly.
