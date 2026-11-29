# -*- coding: utf-8 -*-
"""Unit tests for :mod:`FeedbackMachine.project_batches`.

Unlike :mod:`test_plotting`/:mod:`test_responses` (fully Brightway-free via
synthetic dict/DataFrame fixtures), this module fundamentally wraps
``bd.projects``, so these tests exercise the real API -- but only against
small, disposable, uuid-suffixed scratch projects (a bare bw2data project is
a tiny metadata+SQLite scaffold, not ecoinvent-scale data), never the user's
real, multi-GB project.
"""

import pickle
import uuid

import pytest

bd = pytest.importorskip("bw2data")

from FeedbackMachine import project_batches as pb


_PREFIX = "FeedbackMachine_test_scratch_"


def _unique_name(label):
    return f"{_PREFIX}{label}_{uuid.uuid4().hex[:8]}"


@pytest.fixture
def scratch_source_project():
    """A throwaway, empty project used as a copy source.

    Saves ``bd.projects.current`` before creating the scratch project,
    restores it after the test, then deletes the scratch project by explicit
    name -- never relying on "current" for the delete, and never deleting
    whatever project was current when the test session started. ``bd.projects``
    always has at least a "default" project, so deleting our scratch project
    never trips bw2data's "can't delete the only remaining project" guard.
    """
    original_current = bd.projects.current
    name = _unique_name("source")
    bd.projects.set_current(name, update=False)
    try:
        yield name
    finally:
        bd.projects.set_current(original_current, update=False)
        if name in bd.projects:
            bd.projects.delete_project(name=name, delete_dir=True)


@pytest.fixture
def cleanup_projects():
    """Yield a list; every name appended to it is deleted (registry + dir)
    at teardown, restoring `current` first if a test left it pointed at one
    of them."""
    created = []
    original_current = bd.projects.current
    yield created
    for name in created:
        if name in bd.projects:
            bd.projects.delete_project(name=name, delete_dir=True)
    if bd.projects.current not in bd.projects:
        bd.projects.set_current(original_current, update=False)


# ---------------------------------------------------------------------------
# create_project_copies
# ---------------------------------------------------------------------------

def test_create_project_copies_creates_independent_projects(scratch_source_project, cleanup_projects):
    name_a = _unique_name("a")
    name_b = _unique_name("b")
    cleanup_projects.extend([name_a, name_b])

    pb.create_project_copies(scratch_source_project, [name_a, name_b])

    assert name_a in bd.projects
    assert name_b in bd.projects

    original_current = bd.projects.current
    bd.projects.set_current(name_a, update=False)
    dir_a = bd.projects.dir
    marker = dir_a / "marker_from_a.txt"
    marker.write_text("hello from a")

    bd.projects.set_current(name_b, update=False)
    dir_b = bd.projects.dir
    assert dir_a != dir_b
    assert not (dir_b / "marker_from_a.txt").exists()

    bd.projects.set_current(original_current, update=False)


def test_create_project_copies_raises_on_existing_name_precheck(scratch_source_project, cleanup_projects):
    existing = _unique_name("existing")
    other = _unique_name("other")
    cleanup_projects.append(existing)

    pb.create_project_copies(scratch_source_project, [existing])  # pre-create it

    with pytest.raises(pb.ProjectBatchError, match=existing):
        pb.create_project_copies(scratch_source_project, [existing, other])

    assert other not in bd.projects  # the non-conflicting name was NOT created either


def test_create_project_copies_skip_existing(scratch_source_project, cleanup_projects):
    existing = _unique_name("existing")
    other = _unique_name("other")
    cleanup_projects.extend([existing, other])

    pb.create_project_copies(scratch_source_project, [existing])
    pb.create_project_copies(scratch_source_project, [existing, other], on_exists="skip")

    assert existing in bd.projects
    assert other in bd.projects


def test_create_project_copies_rejects_duplicate_new_names(scratch_source_project):
    name = _unique_name("dup")
    with pytest.raises(pb.ProjectBatchError, match="duplicate"):
        pb.create_project_copies(scratch_source_project, [name, name])
    assert name not in bd.projects


def test_create_project_copies_raises_on_missing_source():
    original_current = bd.projects.current
    with pytest.raises(pb.ProjectBatchError, match="not a registered"):
        pb.create_project_copies(_unique_name("no_such_source"), [_unique_name("x")])
    assert bd.projects.current == original_current


def test_create_project_copies_restores_current_on_mid_batch_failure(scratch_source_project, cleanup_projects, monkeypatch):
    name_a = _unique_name("a")
    name_b = _unique_name("b")
    cleanup_projects.append(name_a)

    original_current = bd.projects.current
    real_copy_project = bd.projects.copy_project
    calls = []

    def flaky_copy_project(new_name, switch=True):
        calls.append(new_name)
        if len(calls) == 2:
            raise RuntimeError("simulated failure on the 2nd copy")
        return real_copy_project(new_name, switch=switch)

    monkeypatch.setattr(bd.projects, "copy_project", flaky_copy_project)

    with pytest.raises(RuntimeError, match="simulated failure"):
        pb.create_project_copies(scratch_source_project, [name_a, name_b])

    assert bd.projects.current == original_current


# ---------------------------------------------------------------------------
# estimate_project_size
# ---------------------------------------------------------------------------

def test_estimate_project_size_positive_and_current_unchanged(scratch_source_project):
    # scratch_source_project is a fresh uuid-suffixed name, so it never equals "default".
    bd.projects.set_current("default", update=False)

    size = pb.estimate_project_size(scratch_source_project)

    assert isinstance(size, int)
    assert size >= 0
    assert bd.projects.current == "default"


# ---------------------------------------------------------------------------
# delete_project_copies
# ---------------------------------------------------------------------------

def test_delete_project_copies_removes_registry_and_directory(scratch_source_project):
    name = _unique_name("todelete")
    pb.create_project_copies(scratch_source_project, [name])

    original_current = bd.projects.current
    bd.projects.set_current(name, update=False)
    project_dir = bd.projects.dir
    bd.projects.set_current(original_current, update=False)

    deleted = pb.delete_project_copies([name], confirm=True)

    assert deleted == [name]
    assert name not in bd.projects
    assert not project_dir.exists()


def test_delete_project_copies_requires_confirm(scratch_source_project, cleanup_projects):
    name = _unique_name("needsconfirm")
    cleanup_projects.append(name)
    pb.create_project_copies(scratch_source_project, [name])

    with pytest.raises(pb.ProjectBatchError, match="confirm"):
        pb.delete_project_copies([name])

    assert name in bd.projects


def test_delete_project_copies_missing_ok(scratch_source_project, cleanup_projects):
    real_name = _unique_name("real")
    missing_name = _unique_name("missing")
    cleanup_projects.append(real_name)
    pb.create_project_copies(scratch_source_project, [real_name])

    with pytest.raises(pb.ProjectBatchError, match=missing_name):
        pb.delete_project_copies([real_name, missing_name], confirm=True)
    assert real_name in bd.projects  # nothing deleted on the aggregate failure

    deleted = pb.delete_project_copies([real_name, missing_name], confirm=True, missing_ok=True)
    assert deleted == [real_name]
    assert real_name not in bd.projects


# ---------------------------------------------------------------------------
# setup_project_batches
# ---------------------------------------------------------------------------

def test_setup_project_batches_returns_index_to_name_mapping(scratch_source_project, cleanup_projects):
    template = _unique_name("batch") + "_{index}"
    mapping = pb.setup_project_batches(scratch_source_project, 3, name_template=template)
    cleanup_projects.extend(mapping.values())

    assert set(mapping) == {0, 1, 2}
    for name in mapping.values():
        assert name in bd.projects


# ---------------------------------------------------------------------------
# merge_batch_results
# ---------------------------------------------------------------------------

def test_merge_batch_results_combines_disjoint_dicts():
    batch_a = {"S0": {"value": 1}, "S1": {"value": 2}}
    batch_b = {"S2": {"value": 3}}

    merged = pb.merge_batch_results([batch_a, batch_b])

    assert merged == {"S0": {"value": 1}, "S1": {"value": 2}, "S2": {"value": 3}}


def test_merge_batch_results_raises_on_overlapping_keys():
    batch_a = {"S0": {"value": 1}}
    batch_b = {"S0": {"value": 999}}

    with pytest.raises(pb.ProjectBatchError, match="S0"):
        pb.merge_batch_results([batch_a, batch_b])


def test_merge_batch_results_warns_and_keeps_last_on_configured(caplog):
    batch_a = {"S0": {"value": 1}}
    batch_b = {"S0": {"value": 999}}

    with caplog.at_level("WARNING"):
        merged = pb.merge_batch_results([batch_a, batch_b], on_duplicate="warn")

    assert merged == {"S0": {"value": 999}}
    assert "S0" in caplog.text


def test_merge_batch_results_accepts_pickle_file_paths(tmp_path):
    path_a = tmp_path / "batch_a.pkl"
    path_b = tmp_path / "batch_b.pkl"
    with open(path_a, "wb") as f:
        pickle.dump({"S0": {"value": 1}}, f)
    with open(path_b, "wb") as f:
        pickle.dump({"S1": {"value": 2}}, f)

    merged = pb.merge_batch_results([path_a, path_b])

    assert merged == {"S0": {"value": 1}, "S1": {"value": 2}}


def test_merge_batch_results_rejects_non_dict_item():
    with pytest.raises(TypeError, match="batches\\[1\\]"):
        pb.merge_batch_results([{"S0": {"value": 1}}, ["not", "a", "dict"]])
