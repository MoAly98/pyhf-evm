from __future__ import annotations

import json

import pytest

from pyhf_jax.workspace import (
    ChannelSpec,
    MeasurementSpec,
    ModifierSpec,
    ParameterConfig,
    SampleSpec,
    WorkspaceSpec,
    get_measurement,
    load_workspace,
    load_workspace_from_file,
)


@pytest.fixture()
def minimal_spec():
    return {
        "channels": [
            {
                "name": "ch",
                "samples": [
                    {
                        "name": "sig",
                        "data": [12.0, 11.0],
                        "modifiers": [
                            {"name": "mu", "type": "normfactor", "data": None}
                        ],
                    },
                    {
                        "name": "bkg",
                        "data": [50.0, 52.0],
                        "modifiers": [],
                    },
                ],
            }
        ],
        "observations": [{"name": "ch", "data": [60.0, 62.0]}],
        "measurements": [
            {"name": "m", "config": {"poi": "mu", "parameters": []}}
        ],
        "version": "1.0.0",
    }


@pytest.fixture()
def multichannel_spec():
    return {
        "channels": [
            {
                "name": "sr",
                "samples": [
                    {
                        "name": "sig",
                        "data": [20.0],
                        "modifiers": [
                            {"name": "mu", "type": "normfactor", "data": None},
                            {
                                "name": "jes",
                                "type": "normsys",
                                "data": {"lo": 0.9, "hi": 1.1},
                            },
                        ],
                    },
                    {
                        "name": "bkg",
                        "data": [100.0],
                        "modifiers": [
                            {
                                "name": "jes",
                                "type": "normsys",
                                "data": {"lo": 0.95, "hi": 1.05},
                            }
                        ],
                    },
                ],
            },
            {
                "name": "cr",
                "samples": [
                    {
                        "name": "bkg",
                        "data": [500.0],
                        "modifiers": [
                            {
                                "name": "jes",
                                "type": "normsys",
                                "data": {"lo": 0.95, "hi": 1.05},
                            }
                        ],
                    }
                ],
            },
        ],
        "observations": [
            {"name": "sr", "data": [120.0]},
            {"name": "cr", "data": [500.0]},
        ],
        "measurements": [
            {"name": "m", "config": {"poi": "mu", "parameters": []}}
        ],
        "version": "1.0.0",
    }


class TestLoadWorkspace:
    def test_parses_version(self, minimal_spec):
        ws = load_workspace(minimal_spec)
        assert ws.version == "1.0.0"

    def test_parses_single_channel_name_and_samples(self, minimal_spec):
        ws = load_workspace(minimal_spec)
        assert len(ws.channels) == 1
        ch = ws.channels[0]
        assert ch.name == "ch"
        assert [s.name for s in ch.samples] == ["sig", "bkg"]

    def test_parses_sample_nominal_data(self, minimal_spec):
        ws = load_workspace(minimal_spec)
        sig = ws.channels[0].samples[0]
        assert sig.nominal_data == [12.0, 11.0]

    def test_parses_normfactor_modifier(self, minimal_spec):
        ws = load_workspace(minimal_spec)
        mod = ws.channels[0].samples[0].modifiers[0]
        assert mod.name == "mu"
        assert mod.modifier_type == "normfactor"
        assert mod.data is None

    def test_sample_with_empty_modifiers(self, minimal_spec):
        ws = load_workspace(minimal_spec)
        bkg = ws.channels[0].samples[1]
        assert bkg.modifiers == []

    def test_observations_keyed_by_channel_name(self, minimal_spec):
        ws = load_workspace(minimal_spec)
        assert ws.observations == {"ch": [60.0, 62.0]}

    def test_parses_measurement_poi(self, minimal_spec):
        ws = load_workspace(minimal_spec)
        meas = ws.measurements[0]
        assert meas.name == "m"
        assert meas.poi == "mu"
        assert meas.parameters == []

    def test_parses_normsys_modifier_data(self, multichannel_spec):
        ws = load_workspace(multichannel_spec)
        sr = next(c for c in ws.channels if c.name == "sr")
        sig = next(s for s in sr.samples if s.name == "sig")
        jes = next(m for m in sig.modifiers if m.name == "jes")
        assert jes.modifier_type == "normsys"
        assert jes.data == {"lo": 0.9, "hi": 1.1}

    def test_parses_histosys_modifier_data(self):
        spec = {
            "channels": [
                {
                    "name": "ch",
                    "samples": [
                        {
                            "name": "bkg",
                            "data": [50.0, 52.0],
                            "modifiers": [
                                {
                                    "name": "bkg_syst",
                                    "type": "histosys",
                                    "data": {
                                        "lo_data": [45.0, 57.0],
                                        "hi_data": [55.0, 47.0],
                                    },
                                }
                            ],
                        }
                    ],
                }
            ],
            "observations": [{"name": "ch", "data": [50.0, 50.0]}],
            "measurements": [
                {"name": "m", "config": {"poi": "", "parameters": []}}
            ],
            "version": "1.0.0",
        }
        ws = load_workspace(spec)
        mod = ws.channels[0].samples[0].modifiers[0]
        assert mod.modifier_type == "histosys"
        assert mod.data == {"lo_data": [45.0, 57.0], "hi_data": [55.0, 47.0]}

    def test_multichannel_preserves_all_channels(self, multichannel_spec):
        ws = load_workspace(multichannel_spec)
        names = {c.name for c in ws.channels}
        assert names == {"sr", "cr"}

    def test_multichannel_observations(self, multichannel_spec):
        ws = load_workspace(multichannel_spec)
        assert ws.observations["sr"] == [120.0]
        assert ws.observations["cr"] == [500.0]

    def test_dataclasses_are_frozen(self, minimal_spec):
        ws = load_workspace(minimal_spec)
        with pytest.raises(AttributeError):
            ws.version = "2.0.0"
        with pytest.raises(AttributeError):
            ws.channels[0].name = "other"


class TestLoadWorkspaceFromFile:
    def test_reads_json_file(self, minimal_spec, tmp_path):
        path = tmp_path / "workspace.json"
        path.write_text(json.dumps(minimal_spec))
        ws = load_workspace_from_file(path)
        assert ws.version == "1.0.0"
        assert ws.channels[0].name == "ch"

    def test_accepts_string_path(self, minimal_spec, tmp_path):
        path = tmp_path / "workspace.json"
        path.write_text(json.dumps(minimal_spec))
        ws = load_workspace_from_file(str(path))
        assert ws.version == "1.0.0"


class TestParameterConfig:
    def test_parses_full_parameter_config(self):
        spec = {
            "channels": [
                {
                    "name": "ch",
                    "samples": [
                        {
                            "name": "sig",
                            "data": [10.0],
                            "modifiers": [
                                {"name": "mu", "type": "normfactor", "data": None}
                            ],
                        }
                    ],
                }
            ],
            "observations": [{"name": "ch", "data": [10.0]}],
            "measurements": [
                {
                    "name": "meas",
                    "config": {
                        "poi": "mu",
                        "parameters": [
                            {
                                "name": "mu",
                                "inits": [2.0],
                                "bounds": [[0.5, 5.0]],
                                "fixed": True,
                            }
                        ],
                    },
                }
            ],
            "version": "1.0.0",
        }
        ws = load_workspace(spec)
        pc = ws.measurements[0].parameters[0]
        assert pc.name == "mu"
        assert pc.inits == [2.0]
        assert pc.bounds == [[0.5, 5.0]]
        assert pc.fixed is True

    def test_optional_fields_default_to_none_and_false(self):
        spec = {
            "channels": [
                {
                    "name": "ch",
                    "samples": [
                        {
                            "name": "sig",
                            "data": [10.0],
                            "modifiers": [
                                {"name": "mu", "type": "normfactor", "data": None}
                            ],
                        }
                    ],
                }
            ],
            "observations": [{"name": "ch", "data": [10.0]}],
            "measurements": [
                {
                    "name": "meas",
                    "config": {
                        "poi": "mu",
                        "parameters": [{"name": "mu"}],
                    },
                }
            ],
            "version": "1.0.0",
        }
        ws = load_workspace(spec)
        pc = ws.measurements[0].parameters[0]
        assert pc.inits is None
        assert pc.bounds is None
        assert pc.fixed is False
        assert pc.sigmas is None


class TestGetMeasurement:
    def test_returns_first_measurement_by_default(self, minimal_spec):
        ws = load_workspace(minimal_spec)
        meas = get_measurement(ws)
        assert meas.name == "m"

    def test_returns_measurement_by_index(self, minimal_spec):
        ws = load_workspace(minimal_spec)
        meas = get_measurement(ws, index=0)
        assert meas.name == "m"

    def test_returns_measurement_by_name(self, minimal_spec):
        ws = load_workspace(minimal_spec)
        meas = get_measurement(ws, name="m")
        assert meas.name == "m"

    def test_unknown_name_raises_value_error(self, minimal_spec):
        ws = load_workspace(minimal_spec)
        with pytest.raises(ValueError, match="not found"):
            get_measurement(ws, name="nonexistent")

    def test_selects_correct_measurement_from_multiple(self):
        spec = {
            "channels": [
                {
                    "name": "ch",
                    "samples": [
                        {
                            "name": "sig",
                            "data": [10.0],
                            "modifiers": [
                                {"name": "mu", "type": "normfactor", "data": None}
                            ],
                        }
                    ],
                }
            ],
            "observations": [{"name": "ch", "data": [10.0]}],
            "measurements": [
                {"name": "first", "config": {"poi": "mu", "parameters": []}},
                {"name": "second", "config": {"poi": "", "parameters": []}},
            ],
            "version": "1.0.0",
        }
        ws = load_workspace(spec)
        assert get_measurement(ws, name="second").name == "second"
        assert get_measurement(ws, index=1).name == "second"
        assert get_measurement(ws).name == "first"
