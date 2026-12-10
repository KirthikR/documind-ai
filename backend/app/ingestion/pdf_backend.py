"""Single import point for PyMuPDF.

PyMuPDF's SWIG-generated bindings emit ``DeprecationWarning: builtin type SwigPyPacked /
SwigPyObject / swigvarlink has no __module__ attribute`` while their C extension
initialises (a known SWIG + Python 3.12 issue, not our code). When that warning is
escalated to an error (``-W error::DeprecationWarning``) the exception is raised inside
C module initialisation and the interpreter segfaults.

Only those exact SWIG messages are ignored, only for the duration of this import. Every
other warning, including any Chroma deprecation, is unaffected. Re-check on upgrades.
"""

import warnings

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r"builtin type (SwigPyPacked|SwigPyObject|swigvarlink) has no __module__",
        category=DeprecationWarning,
    )
    import pymupdf  # noqa: E402

__all__ = ["pymupdf"]
