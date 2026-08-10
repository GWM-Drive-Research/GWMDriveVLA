"""Bundled OpenDriveVLA LLaVA model package.

Model classes are imported by :mod:`llava.model.builder` on demand.  Keeping
the package initializer side-effect free is important because the processor
uses token constants without constructing the multi-billion-parameter model.
"""
