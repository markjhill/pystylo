"""network_nodes / network_edges / write_gexf (stylo.network export)."""
import xml.etree.ElementTree as ET

import pystylo


def _corpus():
    # two clear authors, three samples each -> stable nearest-neighbour structure
    return {
        "austenA": "she was very happy and she was very kind and she smiled often",
        "austenB": "she was very kind and she was very happy and she smiled often",
        "austenC": "she was very happy and kind and she smiled and she was glad",
        "dickensA": "the man walked the dark street and the man was grim and cold",
        "dickensB": "the man walked the cold street and the man was dark and grim",
        "dickensC": "the grim man walked the street and the man was cold and dark",
    }


def _bct():
    return pystylo.bootstrap_consensus(
        texts=_corpus(), mfw_min=5, mfw_max=15, mfw_incr=5, distance="delta"
    )


def test_network_tables_shape_and_weights():
    bct = _bct()
    nodes = pystylo.network_nodes(bct)
    edges = pystylo.network_edges(bct)

    assert list(nodes.columns) == ["Id", "Label", "Group"]
    assert len(nodes) == 6
    # Group is the pre-underscore prefix; here names have no underscore so Group==name
    assert nodes.set_index("Id").loc["austenA", "Group"] == "austenA"

    assert list(edges.columns) == ["Source", "Target", "Weight"]
    assert not edges.empty
    # weights are counts over the 3 MFW settings
    assert edges["Weight"].max() <= bct.n_trees == 3
    assert (edges["Weight"] >= 1).all()
    # sorted heaviest-first
    assert list(edges["Weight"]) == sorted(edges["Weight"], reverse=True)


def test_write_gexf_roundtrips(tmp_path):
    bct = _bct()
    out = tmp_path / "net.gexf"
    returned = pystylo.write_gexf(bct, str(out))
    assert returned == str(out)

    tree = ET.parse(str(out))
    ns = {"g": "http://gexf.net/1.3"}
    nodes = tree.findall(".//g:nodes/g:node", ns)
    edges = tree.findall(".//g:edges/g:edge", ns)
    assert len(nodes) == 6
    assert len(edges) == len(pystylo.network_edges(bct))
    # every edge references real node ids and carries a weight
    ids = {n.get("id") for n in nodes}
    for e in edges:
        assert e.get("source") in ids and e.get("target") in ids
        assert int(e.get("weight")) >= 1
