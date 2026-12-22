"""Bootstrap Consensus Tree (BCT), stylo's signature output.

stylo builds a dendrogram at each setting in an MFW band (``mfw_min`` to
``mfw_max`` by ``mfw_incr``) and then takes the majority-rule consensus of those
trees (``consensus.strength = 0.5``, ``linkage = ward.D``), requiring at least
three trees.

pystylo reproduces this: the per-MFW distances are the parity-verified ones, and
the consensus is standard majority rule. One deliberate difference: stylo (via
R's ``ape``) draws the consensus as an *unrooted* tree, whereas pystylo keeps the
rooted clades from the dendrograms and draws a rooted consensus **cladogram**
with clade-support percentages — the same majority-rule groupings, a clearer
drawing for teaching. Because of that (and R's ward.D vs scipy's ward.D2), BCT is
a faithful reimplementation, not a bit-for-bit parity component.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Set

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, to_tree
from scipy.spatial.distance import squareform

from .corpus import Corpus, corpus_from_texts, load_corpus
from .distances import distance_matrix
from .frequencies import cull, frequency_table

DEFAULT_LINKAGE = "ward"  # scipy's ward (= R ward.D2); stylo's default is ward.D


@dataclass
class BCTResult:
    labels: List[str]
    mfw_values: List[int]
    support: Dict[frozenset, float]   # nontrivial clade -> fraction of trees
    consensus_clades: List[frozenset]  # kept, mutually compatible, support desc
    n_trees: int
    edges: Dict[frozenset, int] = field(default_factory=dict)  # {a,b} -> #trees linked
    params: dict = field(default_factory=dict)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"BCTResult(samples={len(self.labels)}, trees={self.n_trees}, "
            f"consensus_clades={len(self.consensus_clades)})"
        )


def _coerce(obj, dir_, texts_, tok) -> Corpus:
    if obj is not None:
        return obj if isinstance(obj, Corpus) else corpus_from_texts(obj, **tok)
    if dir_ is not None:
        return load_corpus(dir_, **tok)
    if texts_ is not None:
        return corpus_from_texts(texts_, **tok)
    raise ValueError("provide one of: corpus, corpus_dir, texts")


def _condensed(distance_df: pd.DataFrame) -> np.ndarray:
    D = distance_df.values
    D = (D + D.T) / 2.0
    np.fill_diagonal(D, 0.0)
    return squareform(D, checks=False)


def _tree_clades(distance_df: pd.DataFrame, method: str) -> Set[frozenset]:
    """The nontrivial clades (size 2 .. n-1) of the dendrogram for a distance
    matrix."""
    labels = list(distance_df.index)
    n = len(labels)
    root = to_tree(linkage(_condensed(distance_df), method=method))
    clades: Set[frozenset] = set()

    def rec(node) -> tuple:
        if node.is_leaf():
            return (labels[node.id],)
        members = rec(node.left) + rec(node.right)
        if 2 <= len(members) < n:
            clades.add(frozenset(members))
        return members

    rec(root)
    return clades


def _nn_edges(distance_df: pd.DataFrame) -> Set[frozenset]:
    """Each sample's single nearest neighbour as an undirected edge set."""
    labels = list(distance_df.index)
    D = distance_df.values.astype(float).copy()
    np.fill_diagonal(D, np.inf)
    edges: Set[frozenset] = set()
    for i in range(len(labels)):
        j = int(np.argmin(D[i]))
        if labels[i] != labels[j]:
            edges.add(frozenset((labels[i], labels[j])))
    return edges


def _compatible(a: frozenset, b: frozenset) -> bool:
    return a <= b or b <= a or a.isdisjoint(b)


def majority_consensus(clade_sets: Sequence[Set[frozenset]], strength: float = 0.5):
    """Majority-rule consensus of several trees given as sets of clades.

    Returns ``(support, kept)``: ``support`` maps every observed clade to its
    fraction of trees; ``kept`` is the mutually-compatible subset with support
    >= ``strength`` (greedily, highest support first).
    """
    n_trees = len(clade_sets)
    counts: Dict[frozenset, int] = defaultdict(int)
    for clades in clade_sets:
        for c in clades:
            counts[c] += 1
    support = {c: v / n_trees for c, v in counts.items()}

    kept: List[frozenset] = []
    for clade in sorted(support, key=lambda c: (-support[c], -len(c))):
        if support[clade] < strength:
            continue
        if all(_compatible(clade, k) for k in kept):
            kept.append(clade)
    return support, kept


def bootstrap_consensus(
    corpus: Optional[Corpus] = None,
    *,
    corpus_dir: Optional[str] = None,
    texts: Optional[Mapping[str, str]] = None,
    mfw_min: int = 100,
    mfw_max: int = 300,
    mfw_incr: int = 100,
    distance: str = "delta",
    linkage_method: str = DEFAULT_LINKAGE,
    consensus_strength: float = 0.5,
    culling_min: float = 0,
    culling_max: float = 100,
    analyzed_features: str = "w",
    ngram_size: int = 1,
    lang: str = "English.all",
    preserve_case: bool = False,
) -> BCTResult:
    """Compute a Bootstrap Consensus Tree across an MFW band.

    Needs at least three MFW settings (``mfw_min`` to ``mfw_max`` stepping by
    ``mfw_incr``). Provide a corpus as a :class:`Corpus`, ``corpus_dir`` or
    ``texts``.
    """
    tok = dict(features=analyzed_features, ngram_size=ngram_size, lang=lang, preserve_case=preserve_case)
    parsed = _coerce(corpus, corpus_dir, texts, tok)

    freqs = frequency_table(parsed, relative=True)
    culled = cull(freqs, culling_min, culling_max)

    mfw_values = list(range(mfw_min, mfw_max + 1, mfw_incr))
    if len(mfw_values) < 3:
        raise ValueError(
            "a consensus tree needs at least 3 MFW settings; widen mfw_min..mfw_max "
            f"or reduce mfw_incr (got {mfw_values})"
        )
    if culled.shape[0] < 3:
        raise ValueError("a consensus tree needs at least 3 samples")

    clade_sets = []
    edge_counts: Dict[frozenset, int] = defaultdict(int)
    for n in mfw_values:
        table = culled.iloc[:, : min(n, culled.shape[1])]
        dist = distance_matrix(table, distance)
        clade_sets.append(_tree_clades(dist, linkage_method))
        for pair in _nn_edges(dist):
            edge_counts[pair] += 1

    support, kept = majority_consensus(clade_sets, consensus_strength)
    return BCTResult(
        labels=list(culled.index),
        mfw_values=mfw_values,
        support=support,
        consensus_clades=kept,
        n_trees=len(mfw_values),
        edges=dict(edge_counts),
        params=dict(
            distance=distance, linkage_method=linkage_method,
            consensus_strength=consensus_strength,
            culling_min=culling_min, culling_max=culling_max,
        ),
    )


# --- plotting ---------------------------------------------------------------

def _build_tree(labels, kept):
    """Build parent/children maps for a rooted consensus cladogram from the kept
    clades plus singletons, rooted at the full leaf set."""
    universe = frozenset(labels)
    nodes = list(kept)
    nodes += [frozenset({l}) for l in labels]
    if universe not in nodes:
        nodes.append(universe)

    def smallest_container(c):
        candidates = [m for m in nodes if c < m]
        return min(candidates, key=len) if candidates else None

    children = defaultdict(list)
    for node in nodes:
        if node == universe:
            continue
        parent = smallest_container(node)
        if parent is not None:
            children[parent].append(node)
    # Order each node's children: larger clades first, singletons by label.
    for p in children:
        children[p].sort(key=lambda c: (len(c) == 1, -len(c), sorted(c)))
    return universe, children


def plot_bct(bct: BCTResult, *, ax=None):
    """Draw the consensus tree as a rooted cladogram, labelling internal nodes
    with their clade-support percentage."""
    import matplotlib.pyplot as plt

    labels = bct.labels
    universe, children = _build_tree(labels, bct.consensus_clades)

    positions = {}
    depth = {universe: 0}
    leaf_y = [0]

    def assign(node):
        kids = children.get(node, [])
        for k in kids:
            depth[k] = depth[node] + 1
        if not kids:  # leaf (singleton)
            y = leaf_y[0]
            leaf_y[0] += 1
            positions[node] = y
            return y
        ys = [assign(k) for k in kids]
        y = float(np.mean(ys))
        positions[node] = y
        return y

    assign(universe)
    max_depth = max(depth.values())

    def xpos(node):
        return max_depth if len(node) == 1 else depth[node]

    if ax is None:
        _, ax = plt.subplots(figsize=(7, max(3.0, 0.4 * len(labels))))

    def draw(node):
        kids = children.get(node, [])
        x0 = xpos(node)
        for k in kids:
            xk = xpos(k)
            yk = positions[k]
            ax.plot([x0, xk], [yk, yk], color="0.3", lw=1)          # horizontal to child
            ax.plot([x0, x0], [positions[node], yk], color="0.3", lw=1)  # vertical at node
            draw(k)
        if len(node) > 1 and node != universe:
            pct = int(round(bct.support.get(node, 0.0) * 100))
            ax.annotate(f"{pct}%", (x0, positions[node]), fontsize=7, color="C0",
                        xytext=(2, 2), textcoords="offset points")

    draw(universe)

    for leaf in [n for n in positions if len(n) == 1]:
        (label,) = tuple(leaf)
        ax.annotate(str(label), (max_depth, positions[leaf]), fontsize=9,
                    xytext=(6, 0), textcoords="offset points", va="center")

    ax.set_xlim(-0.3, max_depth + 2.0)
    ax.set_ylim(-0.6, max(positions[n] for n in positions if len(n) == 1) + 0.6)
    ax.set_yticks([])
    ax.set_xticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(
        f"Bootstrap consensus tree ({bct.n_trees} trees, "
        f"MFW {bct.mfw_values[0]}–{bct.mfw_values[-1]}, "
        f"strength {bct.params.get('consensus_strength')})"
    )
    ax.figure.tight_layout()
    return ax.figure


# --- network export ---------------------------------------------------------

def network_nodes(bct: BCTResult) -> pd.DataFrame:
    """Gephi-style node table (``Id``, ``Label``, ``Group``) for the samples.
    ``Group`` is the class label (name before the first underscore)."""
    return pd.DataFrame(
        [{"Id": l, "Label": l, "Group": str(l).split("_", 1)[0]} for l in bct.labels]
    )


def network_edges(bct: BCTResult) -> pd.DataFrame:
    """Gephi-style edge table (``Source``, ``Target``, ``Weight``) from the
    bootstrap consensus: ``Weight`` is the number of MFW settings in which the two
    samples were nearest neighbours. Sorted by weight, heaviest first."""
    rows = []
    for pair, w in bct.edges.items():
        a, b = sorted(pair)
        rows.append({"Source": a, "Target": b, "Weight": int(w)})
    rows.sort(key=lambda r: (-r["Weight"], r["Source"], r["Target"]))
    return pd.DataFrame(rows, columns=["Source", "Target", "Weight"])


def write_gexf(bct: BCTResult, path: str) -> str:
    """Write the consensus network to a GEXF 1.3 file (nodes carry a ``group``
    attribute; edges carry their weight), readable by Gephi. Mirrors the output
    of stylo's ``stylo.network`` / ``network.tables`` as a reimplementation —
    edge weights come from pystylo's consensus, not stylo's networkD3 driver.
    Returns ``path``."""
    import xml.etree.ElementTree as ET

    nodes = network_nodes(bct)
    edges = network_edges(bct)
    ns = "http://gexf.net/1.3"
    ET.register_namespace("", ns)
    gexf = ET.Element(f"{{{ns}}}gexf", {"version": "1.3"})
    graph = ET.SubElement(gexf, f"{{{ns}}}graph", {"defaultedgetype": "undirected"})
    attrs = ET.SubElement(graph, f"{{{ns}}}attributes", {"class": "node"})
    ET.SubElement(attrs, f"{{{ns}}}attribute", {"id": "0", "title": "group", "type": "string"})

    nodes_el = ET.SubElement(graph, f"{{{ns}}}nodes")
    for _, row in nodes.iterrows():
        node = ET.SubElement(
            nodes_el, f"{{{ns}}}node", {"id": str(row["Id"]), "label": str(row["Label"])}
        )
        avs = ET.SubElement(node, f"{{{ns}}}attvalues")
        ET.SubElement(avs, f"{{{ns}}}attvalue", {"for": "0", "value": str(row["Group"])})

    edges_el = ET.SubElement(graph, f"{{{ns}}}edges")
    for i, row in enumerate(edges.itertuples(index=False)):
        ET.SubElement(
            edges_el, f"{{{ns}}}edge",
            {"id": str(i), "source": str(row.Source), "target": str(row.Target),
             "weight": str(row.Weight)},
        )

    ET.ElementTree(gexf).write(path, encoding="UTF-8", xml_declaration=True)
    return path
