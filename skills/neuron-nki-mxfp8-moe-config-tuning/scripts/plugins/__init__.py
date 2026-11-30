# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kernel plugins for kct.py. One module per kernel family; see README.md for the API."""

import importlib
import os

_HERE = os.path.dirname(os.path.abspath(__file__))


def plugin_names():
    return sorted(f[:-3] for f in os.listdir(_HERE) if f.endswith(".py") and not f.startswith("_"))


def load(name):
    return importlib.import_module(f"plugins.{name}")


def for_kernel(kernel):
    """The plugin module whose KERNELS contains ``kernel`` (the dump's 'kernel' value)."""
    for name in plugin_names():
        mod = load(name)
        if kernel in getattr(mod, "KERNELS", ()):
            return mod
    raise KeyError(f"no plugin handles kernel {kernel!r} (plugins: {plugin_names()})")
