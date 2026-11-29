# -*- coding: utf-8 -*-
"""Create, size-check, and clean up independent Brightway project copies for
running batches of feedback propagations in separate, concurrent processes.

A single :class:`~FeedbackMachine.machine.FeedbackMachine` /
:class:`~FeedbackMachine.machine_faster.FeedbackMachineFaster` propagation is
strictly sequential (see :mod:`FeedbackMachine.machine_faster`'s "Why there is no
automatic multiprocessing" section) -- the only way to run several scenarios
faster is to run several *independent* propagations in separate processes or
kernels. That is safe *between* processes only if each process points at its
own, fully independent Brightway project: two processes calling
``bd.projects.set_current(...)`` on the *same* project is exactly the pattern
that has corrupted a project's database registry in practice (again, see
:mod:`FeedbackMachine.machine_faster`'s module docstring for the reproduced
incident and the ``SerializedDict.load()`` mechanism behind it).

This module wraps ``bd.projects.copy_project`` / ``bd.projects.delete_project``
-- bw2data's own supported way to produce a genuinely independent project (a
full ``shutil.copytree``, sharing no file with the source) -- into small,
batch-oriented helpers, plus a Brightway-free helper to merge the pickled
results such a batch run produces.

Why project-level isolation, not in-process locking
-----------------------------------------------------
As explained in :mod:`FeedbackMachine.machine_faster`, the corruption happens
inside bw2data itself, unlocked, before any of this package's code runs --
guarding calls this package controls cannot close that hole. Giving every
process its own project directory instead means no two processes ever touch
the same on-disk metadata file, closing the hole by construction rather than
by coordination.

What this module does not do
-------------------------------
It does not launch worker processes, assign scenarios to batches, or define
any environment-variable/CLI convention for telling a worker which project to
use. All of that stays in the calling script, by design -- this module only
produces and cleans up the isolated projects and merges their pickled output.

Concurrency contract
----------------------
The functions in *this module* are themselves no safer to call concurrently
than raw ``bd.projects.set_current`` -- ``create_project_copies`` and
``estimate_project_size`` both call it. Call them from a single, non-parallel
orchestrating process/script: once, up front, to create N project copies
before spawning any workers, and once again, after the workers finish, to
merge results and delete the copies. It is the *copies themselves* -- never
touched by more than one process each -- that are then safe to use
concurrently, not this module's own functions -- and each copy is safe for
exactly one concurrent worker, never more. A Ray *actor* per copy (each actor
processing its scenarios sequentially via repeated calls to itself) is the
recommended shape for that reason, not unbounded ``@ray.remote`` tasks that a
scheduler could pile onto the same project.
"""

import logging
import os
import pickle
import shutil
from pathlib import Path
from typing import Optional

try:
    import bw2data as bd
    _BRIGHTWAY_IMPORT_ERROR: Optional[ImportError] = None
except ImportError as _exc:  # pragma: no cover - exercised only without Brightway
    bd = None
    _BRIGHTWAY_IMPORT_ERROR = _exc


logger = logging.getLogger("FeedbackMachine")


def _require_brightway() -> None:
    """Raise a clear error if the optional Brightway stack is not importable."""
    if bd is None:
        raise ImportError(
            "Project-batch utilities require the Brightway stack (bw2data). "
            "Install the package's dependencies (e.g. `pip install -e .`) in "
            "a Brightway environment."
        ) from _BRIGHTWAY_IMPORT_ERROR


class ProjectBatchError(ValueError):
    """Raised by this module for conflicting, missing, or duplicate project
    and result-key names.

    Subclasses ``ValueError`` so existing ``except ValueError`` code keeps
    working; catch this specifically to distinguish this module's own
    pre-flight validation failures from a raw error bw2data itself might
    raise (e.g. inside ``bd.projects.copy_project``), which this module does
    not catch or wrap.
    """


def _dir_size_bytes(path) -> int:
    """Return the total size, in bytes, of every file under ``path`` (recursive).

    Mirrors ``bw2data.project.ProjectManager.report``'s internal directory-size
    logic (recursive walk + ``os.path.getsize``, symlinks not followed)
    rather than calling ``bd.projects.report()`` itself, which walks and
    ``set_current``s onto *every* registered project -- far more than this
    module ever needs for a single project's size.
    """
    total = 0
    for dirpath, _dirnames, filenames in os.walk(path):
        for filename in filenames:
            filepath = os.path.join(dirpath, filename)
            if not os.path.islink(filepath):
                total += os.path.getsize(filepath)
    return total


def estimate_project_size(project_name) -> int:
    """Return the on-disk size, in bytes, of the Brightway project ``project_name``.

    Works for any registered project, not only the currently active one. If
    ``project_name`` is not already ``bd.projects.current``, this function
    transiently switches to it (``update=False``, so no automatic bw2data
    schema updates run) just long enough to read ``bd.projects.dir``, then
    switches back -- even if reading the size fails.

    Calls ``bd.projects.set_current`` -- see the module docstring's
    "Concurrency contract": call this only from a single, non-concurrent
    orchestrating process/script.

    Parameters
    ----------
    project_name : str
        Name of a project already registered in ``bd.projects``.

    Returns
    -------
    int
        Total size in bytes of every file under the project's directory.

    Raises
    ------
    ProjectBatchError
        If ``project_name`` is not a registered Brightway project.
    """
    _require_brightway()
    if project_name not in bd.projects:
        raise ProjectBatchError(f"'{project_name}' is not a registered Brightway project.")

    original_current = bd.projects.current
    if original_current == project_name:
        return _dir_size_bytes(bd.projects.dir)

    bd.projects.set_current(project_name, update=False)
    try:
        return _dir_size_bytes(bd.projects.dir)
    finally:
        bd.projects.set_current(original_current, update=False)


def create_project_copies(source_project, new_names, *, on_exists="raise", check_disk_space=True) -> list:
    """Make one independent Brightway project copy per name in ``new_names``.

    Thin, batch-oriented wrapper over ``bd.projects.copy_project`` -- see the
    module docstring for why an independent project copy (not a shared
    project) is the safe way to prepare N projects for N concurrently
    running processes/kernels.

    Switches ``bd.projects.current`` to ``source_project`` exactly once (not
    once per copy) and makes every copy with
    ``bd.projects.copy_project(name, switch=False)``, so ``current`` stays
    parked on ``source_project`` throughout; the project that was current
    before this call is restored afterward, even if a copy fails partway
    through the batch.

    Every name in ``new_names`` (and ``source_project`` itself) is validated
    *before* anything is switched or copied, so an ``on_exists="raise"``
    failure, or a duplicate within ``new_names``, never changes ``current``
    and never leaves a partial batch of copies behind.

    Calls ``bd.projects.set_current`` -- see the module docstring's
    "Concurrency contract": never call this from more than one process
    against the same ``source_project`` at the same time.

    Parameters
    ----------
    source_project : str
        Name of the existing, already-populated Brightway project to copy.
    new_names : sequence of str
        Names for the new, independent copies. Must not contain duplicates.
    on_exists : {"raise", "skip"}, optional
        What to do when a name in ``new_names`` already names a registered
        project. ``"raise"`` (default) raises :class:`ProjectBatchError`
        naming every conflicting name, before copying anything. ``"skip"``
        logs and leaves the existing project untouched, treating it as
        already prepared.
    check_disk_space : bool, optional
        If ``True`` (default), estimate whether there is likely enough free
        disk space for the copies that will actually be made (a 10% safety
        margin over ``estimate_project_size(source_project) * n_to_create``)
        and log a warning if not. Advisory only -- never blocks the copy.

    Returns
    -------
    list of str
        ``new_names``, unchanged, once every one names an existing,
        independent project (freshly copied or pre-existing and skipped).

    Raises
    ------
    ProjectBatchError
        If ``source_project`` is not registered; if ``new_names`` is empty or
        contains a duplicate; or if ``on_exists="raise"`` and one or more
        names already exist.
    """
    _require_brightway()

    new_names = list(new_names)
    if not new_names:
        raise ProjectBatchError("new_names must not be empty.")
    duplicates = {name for name in new_names if new_names.count(name) > 1}
    if duplicates:
        raise ProjectBatchError(f"new_names contains duplicate(s): {sorted(duplicates)}")
    if on_exists not in ("raise", "skip"):
        raise ProjectBatchError(f"on_exists must be 'raise' or 'skip', got {on_exists!r}.")
    if source_project not in bd.projects:
        raise ProjectBatchError(f"'{source_project}' is not a registered Brightway project.")

    existing = [name for name in new_names if name in bd.projects]
    if existing and on_exists == "raise":
        raise ProjectBatchError(
            f"Project name(s) already exist: {existing}. Pass on_exists='skip' to "
            "treat them as already prepared, or choose different names."
        )

    to_create = [name for name in new_names if name not in existing]

    if check_disk_space and to_create:
        try:
            source_size = estimate_project_size(source_project)
            # .dir.parent is the shared base projects directory regardless of
            # which project is current, so this needs no set_current at all.
            free_space = shutil.disk_usage(bd.projects.dir.parent).free
            required = source_size * len(to_create) * 1.1
            if required > free_space:
                logger.warning(
                    "Copying '%s' %d time(s) needs an estimated %.2f GB, but only "
                    "%.2f GB is free. Proceeding anyway -- this is advisory only.",
                    source_project, len(to_create), required / 1e9, free_space / 1e9,
                )
        except Exception as err:  # pragma: no cover - advisory check must never block a copy
            logger.warning("Could not check disk space before copying: %r", err)

    for name in existing:
        logger.info("Project '%s' already exists -- skipping (on_exists='skip').", name)

    original_current = bd.projects.current
    try:
        bd.projects.set_current(source_project, update=False)
        for name in to_create:
            logger.info("Copying project '%s' -> '%s'...", source_project, name)
            bd.projects.copy_project(name, switch=False)
    finally:
        bd.projects.set_current(original_current, update=False)

    return list(new_names)


def setup_project_batches(source_project, n_batches, *, name_template="{source}_batch{index}",
                           on_exists="raise", check_disk_space=True) -> dict:
    """Convenience wrapper: create ``n_batches`` project copies and return an
    index -> project-name mapping.

    Generates ``new_names = [name_template.format(source=source_project,
    index=i) for i in range(n_batches)]`` and calls
    :func:`create_project_copies` with the remaining keyword arguments passed
    straight through -- the one function most callers reach for; everything
    it does is also reachable directly via :func:`create_project_copies` for
    callers who want more control (e.g. explicit, non-templated names).

    Returns a plain ``{index: project_name}`` mapping and nothing more: how a
    calling script assigns scenarios to batches, tells each worker
    process/kernel which project name to use, or launches the workers
    themselves is left entirely to that script (see the module docstring's
    "What this module does not do").

    Parameters
    ----------
    source_project : str
        Name of the existing, already-populated Brightway project to copy.
    n_batches : int
        Number of independent copies to create. Must be a positive integer.
    name_template : str, optional
        A ``str.format`` template with ``{source}`` and ``{index}``
        placeholders (``index`` runs ``0`` .. ``n_batches - 1``). Default
        ``"{source}_batch{index}"``.
    on_exists, check_disk_space
        Forwarded to :func:`create_project_copies`.

    Returns
    -------
    dict of int to str
        ``{0: <first copy's name>, 1: <second copy's name>, ...}``.

    Raises
    ------
    ProjectBatchError
        If ``n_batches`` is not a positive integer, or as raised by
        :func:`create_project_copies`.
    """
    if not isinstance(n_batches, int) or n_batches < 1:
        raise ProjectBatchError(f"n_batches must be a positive integer, got {n_batches!r}.")

    names = [name_template.format(source=source_project, index=i) for i in range(n_batches)]
    create_project_copies(source_project, names, on_exists=on_exists, check_disk_space=check_disk_space)
    return dict(enumerate(names))


def delete_project_copies(names, *, delete_dir=True, missing_ok=False, confirm=False) -> list:
    """Delete one or more Brightway project copies (registry entry + directory).

    Thin batch wrapper over ``bd.projects.delete_project``. Every name in
    ``names`` is checked against ``bd.projects`` *before* deleting anything
    (unless ``missing_ok=True``), so a typo in one of several names raises
    before any of the others are touched.

    This function is destructive and, with ``delete_dir=True`` (the
    default), irreversible: it does not verify that ``names`` actually came
    from :func:`create_project_copies` / :func:`setup_project_batches`, so a
    mistaken name -- including the source project itself -- is deleted
    exactly as if it were a batch copy. ``confirm=True`` must be passed
    explicitly at every call site; there is no default under which this
    function deletes anything.

    If one of ``names`` happens to be ``bd.projects.current`` when it is
    deleted, ``bd.projects.delete_project`` will, as one of its own
    documented side effects, switch ``current`` to ``"default"`` (or an
    arbitrary remaining project); this function does not special-case or
    undo that.

    On Windows, with ``delete_dir=True``, this raises ``PermissionError`` if
    any process still holds one of ``names``' SQLite files open -- confirmed
    directly: a Ray actor that had ``set_current`` onto its own dedicated
    project keeps that file handle open for as long as the actor *process*
    is alive, even after its last task has returned and been collected with
    ``ray.get``. Terminate/kill worker processes or actors first (and give
    the OS a moment to release the handle) before calling this.

    Parameters
    ----------
    names : sequence of str
        Project names to delete.
    delete_dir : bool, optional
        Passed to ``bd.projects.delete_project``. Default ``True`` --
        reclaims disk space, matching this function's purpose as batch
        *cleanup*. Pass ``False`` to only deregister the names, keeping
        their directories (and disk usage) intact.
    missing_ok : bool, optional
        If ``False`` (default), raise if any name in ``names`` is not a
        registered project. If ``True``, silently skip missing names.
    confirm : bool, optional
        Must be ``True`` or this function raises without deleting anything.
        Default ``False``.

    Returns
    -------
    list of str
        Names actually deleted (excludes any skipped via ``missing_ok=True``).

    Raises
    ------
    ProjectBatchError
        If ``confirm`` is not ``True``; or if ``missing_ok=False`` and one or
        more ``names`` are not registered projects.
    """
    _require_brightway()

    if confirm is not True:
        raise ProjectBatchError(
            "delete_project_copies is destructive -- pass confirm=True to proceed."
        )

    names = list(names)
    missing = [name for name in names if name not in bd.projects]
    if missing and not missing_ok:
        raise ProjectBatchError(f"Project name(s) not registered: {missing}. Pass missing_ok=True to skip them.")

    to_delete = [name for name in names if name not in missing]
    for name in to_delete:
        logger.info("Deleting project '%s' (delete_dir=%s)...", name, delete_dir)
        bd.projects.delete_project(name=name, delete_dir=delete_dir)

    return to_delete


def merge_batch_results(batches, *, on_duplicate="raise") -> dict:
    """Combine per-batch result dicts into one, detecting keys that collide
    across batches.

    Matches the shape produced by pickling ``{scenario_id:
    collect_results_for_plotting(machine)}`` once per batch process: each
    item of ``batches`` is either a path to such a pickle file (``str`` or
    ``pathlib.Path``, loaded with ``pickle.load``) or an already-unpickled
    dict, in either case ``{scenario_id: results_bundle, ...}``. A key
    present in more than one batch almost always means the scenario list was
    partitioned incorrectly (the same scenario run in two batches) -- the
    main failure mode this function exists to catch.

    Requires no Brightway import and no live project; operates purely on the
    pickled/in-memory dicts, so it can run in a lightweight environment
    separate from whichever one(s) produced them.

    Parameters
    ----------
    batches : sequence of (str or pathlib.Path or dict)
        One entry per batch: a path to a pickle file, or an already-loaded
        dict.
    on_duplicate : {"raise", "warn"}, optional
        What to do when the same key appears in more than one batch.
        ``"raise"`` (default) raises :class:`ProjectBatchError` listing every
        colliding key, without returning a partial merge. ``"warn"`` logs a
        warning per colliding key and keeps the *last* batch's value for
        that key (plain ``dict.update`` semantics, applied in the order
        ``batches`` is given).

    Returns
    -------
    dict
        The merged ``{scenario_id: results_bundle, ...}`` dict.

    Raises
    ------
    TypeError
        If an item of ``batches`` is not a ``str``/``pathlib.Path``/``dict``,
        or a path does not unpickle to a ``dict``.
    ProjectBatchError
        If ``on_duplicate="raise"`` and any key appears in more than one
        batch.
    """
    if on_duplicate not in ("raise", "warn"):
        raise ProjectBatchError(f"on_duplicate must be 'raise' or 'warn', got {on_duplicate!r}.")

    loaded = []
    for i, item in enumerate(batches):
        if isinstance(item, dict):
            loaded.append(item)
        elif isinstance(item, (str, Path)):
            with open(item, "rb") as f:
                batch_dict = pickle.load(f)
            if not isinstance(batch_dict, dict):
                raise TypeError(f"batches[{i}] ({item!r}) did not unpickle to a dict.")
            loaded.append(batch_dict)
        else:
            raise TypeError(f"batches[{i}] must be a str, pathlib.Path, or dict, got {type(item)!r}.")

    merged = {}
    duplicate_keys = set()
    for batch_dict in loaded:
        duplicate_keys.update(set(merged) & set(batch_dict))
        merged.update(batch_dict)

    if duplicate_keys:
        if on_duplicate == "raise":
            raise ProjectBatchError(
                f"Key(s) present in more than one batch: {sorted(duplicate_keys)}. "
                "This usually means the scenario list was partitioned incorrectly."
            )
        for key in sorted(duplicate_keys):
            logger.warning("Key '%s' present in more than one batch -- keeping the last batch's value.", key)

    return merged
