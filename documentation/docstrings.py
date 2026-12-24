"""Griffe extension for the API pages (not a page: see exclude_docs in mkdocs.yml). The package's docstrings are plain text: the
characters Markdown or HTML would swallow (<gps0>, a * b) are escaped."""
import re

import griffe


class PlainDocstrings(griffe.Extension):
    def on_instance(self, *, obj, **kwargs):
        if obj.docstring and not obj.is_alias:
            obj.docstring.value = re.sub(r"([\\`*_\[\]<])", lambda m: "&lt;" if m[1] == "<" else "\\" + m[1], obj.docstring.value)
