# -*- coding: utf-8 -*-
"""Tests for ``FeedbackMachine._validate_inputs``.

These build a `FeedbackMachine` from an in-memory config. Construction performs
validation and initializes stocks but touches no Brightway data, so the tests run
without a configured Brightway project (the engine's Brightway imports are
optional at import time).
"""

import copy

import pytest

from FeedbackMachine import FeedbackMachine
from FeedbackMachine import responses as rmf


def _registry():
    reg = rmf.ModelRegistry()
    reg.register("resp", rmf.ExactModel(lambda x: 1.0))
    reg.register("modu", rmf.ExactModel(lambda x: 1.0))
    return reg


def valid_config():
    """A minimal but complete, valid ``dict_feedbacks``."""
    registry = _registry()
    exogenous_dict = {
        "act1": {"values": [20], "type": "exogenous demand", "times": [0]},
        "act2": {"values": [20], "type": "exogenous demand", "times": [0]},
    }
    effects = {
        ("act2", "act1"): {"type": "efficiency modification", "response": "resp"},
        ("FB", "FB"): {"type": "induced demand", "values": rmf.PatternLookup([[0]]), "modulation": "modu"},
    }
    feedback = {
        "flow": ("bio", "1", {}),
        "exogenous_dict": exogenous_dict,
        "effects": effects,
        "foreground_name": "FB1",
        "suffix": "_a",
        "functional_unit_name": "FB",
        "mode": "pattern",
        "feedback_driver_level_pattern": rmf.PatternLookup([[1, 0.5]]),
        "exogenous_feedback_driver_level_evolution": lambda t: 0.0,
    }
    return {
        "feedbacks": {"FB1": feedback},
        "settings": {
            "suffix_base_copyact": "_year",
            "first_emission_time": None,
            "method": ("some", "method"),
            "time_horizon": 5,
            "biosphere_name": "biosphere",
            "database_dates_bg": {},
            "mode": "pattern",
            "FU_perturbation": "1",
            "response_models": registry,
        },
    }


# NOTE: first_emission_time is only used inside propagate(); __init__ calls
# exogenous_feedback_driver_level_evolution(0), which here ignores its argument, so None is fine.


def test_valid_config_constructs():
    fm = FeedbackMachine(valid_config())
    assert fm.time_horizon == 5
    assert fm.FU_perturbation == "1"


def test_missing_top_level_key():
    cfg = valid_config()
    del cfg["settings"]
    with pytest.raises(ValueError, match="top-level key 'settings'"):
        FeedbackMachine(cfg)


def test_missing_settings_key():
    cfg = valid_config()
    del cfg["settings"]["method"]
    with pytest.raises(ValueError, match="settings is missing required key"):
        FeedbackMachine(cfg)


def test_empty_feedbacks():
    cfg = valid_config()
    cfg["feedbacks"] = {}
    with pytest.raises(ValueError, match="is empty"):
        FeedbackMachine(cfg)


def test_feedback_missing_key():
    cfg = valid_config()
    del cfg["feedbacks"]["FB1"]["effects"]
    with pytest.raises(ValueError, match="missing required key"):
        FeedbackMachine(cfg)


def test_duplicate_suffix():
    cfg = valid_config()
    fb2 = copy.deepcopy(cfg["feedbacks"]["FB1"])
    fb2["flow"] = ("bio", "2", {})
    # same suffix "_a" -> should be rejected
    cfg["feedbacks"]["FB2"] = fb2
    with pytest.raises(ValueError, match="reuses suffix"):
        FeedbackMachine(cfg)


def test_unknown_response_model():
    cfg = valid_config()
    cfg["feedbacks"]["FB1"]["effects"][("act2", "act1")]["response"] = "does_not_exist"
    with pytest.raises(ValueError, match="response model 'does_not_exist' is not registered"):
        FeedbackMachine(cfg)


def test_unknown_modulation_model():
    cfg = valid_config()
    cfg["feedbacks"]["FB1"]["effects"][("FB", "FB")]["modulation"] = "nope"
    with pytest.raises(ValueError, match="modulation model 'nope' is not registered"):
        FeedbackMachine(cfg)


def test_efficiency_target_without_exogenous_entry():
    cfg = valid_config()
    # 'act1' is the efficiency-modified activity; remove its exogenous entry.
    del cfg["feedbacks"]["FB1"]["exogenous_dict"]["act1"]
    with pytest.raises(ValueError, match="no entry in this feedback's exogenous_dict"):
        FeedbackMachine(cfg)


def test_unknown_effect_type():
    cfg = valid_config()
    cfg["feedbacks"]["FB1"]["effects"][("act2", "act1")]["type"] = "teleport"
    with pytest.raises(ValueError, match="unknown effect type"):
        FeedbackMachine(cfg)


def test_fu_perturbation_not_matching_any_flow():
    cfg = valid_config()
    cfg["settings"]["FU_perturbation"] = "999"
    with pytest.raises(ValueError, match="does not match any feedback flow"):
        FeedbackMachine(cfg)


def test_demand_pattern_lookup_is_queried_for_accumulated_and_instantaneous_demand():
    """Regression test: machine.py must call ``PatternLookup.query()`` on the
    induced-demand "values" entry (not use it as a plain list), for both the
    accumulated (delayed) and instantaneous demand-computation passes.
    """
    cfg = valid_config()
    cfg["feedbacks"]["FB1"]["effects"][("FB", "FB")]["values"] = rmf.PatternLookup(
        [[3.0, 5.0]]
    )
    fm = FeedbackMachine(cfg)

    fm.update_stocks_demands_and_compute_new_feedback_driver_level(g={"1": 2.0}, time_step=0)
    # emission_t (2.0) * the pattern's t+1 coefficient (5.0), read after the
    # delay shift -- proves the queried pattern (not the raw list) drives the
    # accumulated/delayed demand stock.
    assert fm.demand_states_endo_total["FB1"][("FB", "FB")] == pytest.approx(10.0)

    fm.prepare_inputs_for_instantaneous_matrices()
    # pattern's t=0 coefficient (3.0) * the "modu" modulation model (constant
    # 1.0) -- proves the queried pattern drives the instantaneous path too.
    modulated_demand = fm.feedbacks["FB1"]["effects_instant"][("FB", "FB")]["modulated_demand"]
    assert modulated_demand[0][0] == pytest.approx(3.0)


def test_pipeline_length_defaults_to_time_horizon():
    fm = FeedbackMachine(valid_config())
    assert fm.pipeline_length == 5
    assert fm.stock_counts["FB1"].shape == (0, 5)


@pytest.mark.parametrize("bad", [4, 7.5, "10"])
def test_pipeline_length_must_be_an_integer_at_least_the_horizon(bad):
    cfg = valid_config()
    cfg["settings"]["pipeline_length"] = bad
    with pytest.raises(ValueError, match="pipeline_length"):
        FeedbackMachine(cfg)


def test_pipeline_length_keeps_the_pattern_past_the_horizon():
    """With pipeline_length > time_horizon, a pattern longer than the horizon is kept in the stocks."""
    cfg = valid_config()
    cfg["settings"]["pipeline_length"] = 8
    cfg["feedbacks"]["FB1"]["feedback_driver_level_pattern"] = rmf.PatternLookup([[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]])
    cfg["feedbacks"]["FB1"]["effects"][("FB", "FB")]["values"] = rmf.PatternLookup(
        [[0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0]]
    )
    fm = FeedbackMachine(cfg)
    assert fm.stock_counts["FB1"].shape == (0, 8)

    fm.update_stocks_demands_and_compute_new_feedback_driver_level(g={"1": 1.0}, time_step=0)

    # One shift left: the pattern's value for year t+1 applies now, the rest (to t+7) is queued.
    assert fm.stock_counts["FB1"][0].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 0.0]
    assert fm.delayed_demands_counts["FB1"][("FB", "FB")][-1].tolist() == [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 0.0]


def test_pattern_longer_than_the_pipeline_raises_a_clear_error():
    cfg = valid_config()
    cfg["feedbacks"]["FB1"]["feedback_driver_level_pattern"] = rmf.PatternLookup([[1.0] * 6])  # time_horizon is 5
    fm = FeedbackMachine(cfg)
    with pytest.raises(ValueError, match="pipeline_length"):
        fm.update_stocks_demands_and_compute_new_feedback_driver_level(g={"1": 1.0}, time_step=0)
