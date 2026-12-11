"""CDI Workbench: processing and inspection of single-shot coherent diffraction imaging data.

The processing steps (``workbench.steps``) turn raw detector frames into photon-counted patterns,
find the hits, reconstruct them with k2rNN and group the reconstructions; ``workbench.lib`` holds
their shared helpers and the data locations (``workbench.lib.paths``), ``workbench.detectors`` the
detector codes.
"""

__version__ = "1.2.0"  # CDI Workbench release (semantic versioning; see CHANGELOG.md)


def Versions() -> dict:
    """The versions of CDI Workbench and of the k2rnn package it uses (recorded in the outputs)."""
    import k2rnn

    return {"workbench": __version__, "k2rnn": k2rnn.__version__}
