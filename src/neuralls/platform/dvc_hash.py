"""The md5 DVC records for an out, computed by DVC's own data library."""

from __future__ import annotations

import os
from importlib.util import find_spec
from pathlib import Path
from typing import Final

from neuralls.platform.dvc_command import DvcNotInstalledError

_DVC_DATA_MODULE: Final = "dvc_data"
_HASH_NAME: Final = "md5"
"""The hash DVC 3 records: of the raw bytes, with no line-ending conversion."""
_UNUSED_STORE: Final = "unused"
"""The path of the in-memory object store DVC's builder asks for; a dry run puts no file in it."""


def dvc_md5(path: Path) -> str:
    """The md5 ``dvc.lock`` records for the file or directory at ``path``; it only reads.

    A directory's is the md5 of DVC's listing of its files, ending in ``.dir``; an empty
    subdirectory is not listed. A file ``.dvcignore`` leaves out is counted here, so an out
    holding one never has the recorded md5. ``dvc_data`` is imported here and not at the top of
    the module because only the ``pipeline`` dependency group installs it.

    Example:
        A directory holding one empty ``a.txt`` and the same directory with an empty
        subdirectory ``b/`` have the same md5; renaming ``a.txt`` changes it.

    Raises:
        DvcNotInstalledError: The environment has no DVC.
        FileNotFoundError: Nothing is at ``path``.
    """
    if find_spec(_DVC_DATA_MODULE) is None:
        raise DvcNotInstalledError
    from dvc_data.hashfile.build import build
    from dvc_data.hashfile.db import HashFileDB
    from dvc_objects.fs import MemoryFileSystem, localfs

    store = HashFileDB(MemoryFileSystem(), _UNUSED_STORE)
    _, _, built = build(store, os.path.abspath(path), localfs, _HASH_NAME, dry_run=True)
    return built.oid
