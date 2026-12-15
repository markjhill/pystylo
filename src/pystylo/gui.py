"""An ipywidgets control panel for pystylo, the notebook/Colab equivalent of
stylo's Tcl/Tk dialog.

Call :func:`gui` in a Jupyter or Google Colab cell to get interactive controls
(corpus, features, MFW band, culling, distance measure, analysis type) and a
Run button that renders a dendrogram, PCA/MDS scatter, or the distance table.

ipywidgets and matplotlib are imported lazily, so importing pystylo never
requires them. Install them with ``pip install pystylo[gui]``.

In some Google Colab runtimes you may first need::

    from google.colab import output
    output.enable_custom_widget_manager()
"""

from __future__ import annotations

from typing import Mapping, Optional

from .analysis import stylo
from .corpus import Corpus
from .distances import DISTANCES

# Analysis-type labels shown in the dropdown.
_ANALYSES = ["Cluster analysis (dendrogram)", "Bootstrap consensus tree",
             "PCA", "MDS", "Cross-validation (MFW curve)", "Distance table"]

# Canonical, de-duplicated distance names for the dropdown.
_MEASURES = ["delta", "argamon", "eder", "eder.simple", "wurzburg", "cosine",
             "canberra", "euclidean", "manhattan", "minmax"]


def _require(module: str):
    try:
        return __import__(module)
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            f"pystylo.gui needs {module!r}. Install the GUI extra with "
            "`pip install pystylo[gui]` (or `pip install ipywidgets matplotlib`)."
        ) from exc


def _stem(filename: str) -> str:
    name = filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    return name[:-4] if name.lower().endswith(".txt") else name


def _uploaded_texts(upload_widget) -> Mapping[str, str]:
    """Read an ipywidgets FileUpload value into {name: text}, handling both
    the v7 (dict) and v8 (tuple) payload shapes."""
    value = upload_widget.value
    texts = {}
    if isinstance(value, dict):  # ipywidgets 7
        for fname, info in value.items():
            texts[_stem(fname)] = bytes(info["content"]).decode("utf-8", errors="replace")
    else:  # ipywidgets 8: tuple of dicts
        for info in value:
            texts[_stem(info["name"])] = bytes(info["content"]).decode("utf-8", errors="replace")
    return texts


def build_gui(corpus: Optional[Corpus] = None):
    """Build and return the widget container (without displaying it).

    Pass a pre-parsed :class:`Corpus` to skip the upload/path controls.
    Separated from :func:`gui` so it can be constructed and tested headlessly.
    """
    widgets = _require("ipywidgets")

    upload = widgets.FileUpload(accept=".txt", multiple=True, description="Upload .txt")
    path = widgets.Text(description="or folder:", placeholder="path to a corpus directory",
                        layout=widgets.Layout(width="420px"))
    features = widgets.Dropdown(options=[("words", "w"), ("characters", "c")], value="w",
                                description="features:")
    ngram = widgets.BoundedIntText(value=1, min=1, max=10, description="n-gram:")
    mfw_min = widgets.BoundedIntText(value=100, min=1, max=100000, description="MFW min:")
    mfw_max = widgets.BoundedIntText(value=100, min=1, max=100000, description="MFW max:")
    mfw_incr = widgets.BoundedIntText(value=100, min=1, max=100000, description="MFW incr:")
    cull_min = widgets.BoundedIntText(value=0, min=0, max=100, description="cull min %:")
    cull_max = widgets.BoundedIntText(value=100, min=0, max=100, description="cull max %:")
    distance = widgets.Dropdown(options=_MEASURES, value="delta", description="distance:")
    analysis = widgets.Dropdown(options=_ANALYSES, value=_ANALYSES[0], description="analysis:")
    classifier = widgets.Dropdown(
        options=["delta", "knn", "svm", "naivebayes", "nsc"], value="delta",
        description="classifier:",
    )
    preserve_case = widgets.Checkbox(value=False, description="preserve case")
    run = widgets.Button(description="Run", button_style="primary", icon="play")
    out = widgets.Output()

    corpus_row = (
        [widgets.HTML("<b>Corpus:</b> using the Corpus passed to build_gui()")]
        if corpus is not None
        else [upload, path]
    )

    def _gather_corpus():
        if corpus is not None:
            return corpus
        texts = _uploaded_texts(upload)
        if texts:
            return texts  # stylo(texts=...) accepts a {name: text} mapping
        if path.value.strip():
            return path.value.strip()  # directory path
        raise ValueError("No corpus: upload .txt files or enter a folder path.")

    def _on_run(_):
        out.clear_output(wait=True)
        with out:
            plt = _require("matplotlib").pyplot
            try:
                src = _gather_corpus()
                choice = analysis.value

                if choice == "Bootstrap consensus tree":
                    from . import consensus as _bct

                    src_kw = (
                        {"corpus": src} if isinstance(src, Corpus)
                        else {"corpus_dir": src} if isinstance(src, str)
                        else {"texts": src}
                    )
                    result = _bct.bootstrap_consensus(
                        mfw_min=mfw_min.value, mfw_max=mfw_max.value, mfw_incr=mfw_incr.value,
                        distance=distance.value, culling_min=cull_min.value,
                        culling_max=cull_max.value, analyzed_features=features.value,
                        ngram_size=ngram.value, preserve_case=preserve_case.value, **src_kw,
                    )
                    print(f"{result.n_trees} trees over MFW "
                          f"{result.mfw_values[0]}–{result.mfw_values[-1]}, "
                          f"{len(result.consensus_clades)} consensus clade(s)")
                    _bct.plot_bct(result)
                    plt.show()
                    return

                if choice == "Cross-validation (MFW curve)":
                    from . import classification as _cls
                    from . import plotting as _plt

                    cv = _cls.cross_validate(
                        src,
                        mfw_min=mfw_min.value, mfw_max=mfw_max.value, mfw_incr=mfw_incr.value,
                        method="loo", distance=distance.value, classifier=classifier.value,
                        culling_min=cull_min.value, culling_max=cull_max.value,
                        analyzed_features=features.value, ngram_size=ngram.value,
                        preserve_case=preserve_case.value,
                    )
                    print(f"Leave-one-out ({classifier.value}) over MFW "
                          f"{cv.mfw_values[0]}–{cv.mfw_values[-1]}: "
                          f"best {cv.best_mfw} MFW at {cv.best_accuracy * 100:.1f}%")
                    _plt.plot_cv_accuracy(cv)
                    plt.show()
                    return

                kwargs = dict(
                    mfw_min=mfw_min.value, mfw_max=mfw_max.value,
                    culling_min=cull_min.value, culling_max=cull_max.value,
                    distance=distance.value, analyzed_features=features.value,
                    ngram_size=ngram.value, preserve_case=preserve_case.value,
                )
                if isinstance(src, Corpus):
                    result = stylo(corpus=src, **kwargs)
                elif isinstance(src, str):
                    result = stylo(corpus_dir=src, **kwargs)
                else:
                    result = stylo(texts=src, **kwargs)

                choice = analysis.value
                if choice == "Distance table":
                    import IPython.display as ipd

                    print(f"{result.table_with_mfw.shape[0]} samples, "
                          f"{len(result.features)} features, distance={distance.value}")
                    ipd.display(result.distance_table.round(4))
                else:
                    from . import plotting

                    if choice.startswith("Cluster"):
                        plotting.plot_dendrogram(result.distance_table)
                    elif choice == "PCA":
                        plotting.plot_pca(result.table_with_mfw)
                    elif choice == "MDS":
                        plotting.plot_mds(result.distance_table)
                    plt.show()
            except Exception as exc:  # surface errors in the output area
                print(f"Error: {exc}")

    run.on_click(_on_run)

    controls = widgets.VBox([
        widgets.HTML("<h3>pystylo</h3>"),
        *corpus_row,
        widgets.HBox([features, ngram, preserve_case]),
        widgets.HBox([mfw_min, mfw_max, mfw_incr]),
        widgets.HBox([cull_min, cull_max]),
        widgets.HBox([distance, analysis]),
        widgets.HBox([classifier]),
        run,
        out,
    ])
    return controls


def gui(corpus: Optional[Corpus] = None):
    """Display the pystylo control panel in a notebook/Colab cell and return it."""
    panel = build_gui(corpus)
    try:
        from IPython.display import display

        display(panel)
    except ImportError:  # pragma: no cover - not in an IPython environment
        pass
    return panel
