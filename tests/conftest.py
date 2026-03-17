from __future__ import annotations

import pytest


@pytest.fixture()
def normfactor_only_spec():
    """Signal with normfactor, background with no modifiers."""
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
def correlated_background_spec():
    """Matches pyhf.simplemodels.correlated_background layout."""
    return {
        "channels": [
            {
                "name": "single_channel",
                "samples": [
                    {
                        "name": "background",
                        "data": [50.0, 52.0],
                        "modifiers": [
                            {
                                "name": "correlated_bkg_uncertainty",
                                "type": "histosys",
                                "data": {
                                    "lo_data": [45.0, 57.0],
                                    "hi_data": [55.0, 47.0],
                                },
                            }
                        ],
                    },
                    {
                        "name": "signal",
                        "data": [12.0, 11.0],
                        "modifiers": [
                            {"name": "mu", "type": "normfactor", "data": None}
                        ],
                    },
                ],
            }
        ],
        "observations": [{"name": "single_channel", "data": [60.0, 62.0]}],
        "measurements": [
            {"name": "m", "config": {"poi": "mu", "parameters": []}}
        ],
        "version": "1.0.0",
    }


@pytest.fixture()
def multichannel_shared_normsys_spec():
    """Two channels sharing a normsys parameter."""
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


@pytest.fixture()
def staterror_spec():
    """Background with staterror uncertainties."""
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
                        "modifiers": [
                            {
                                "name": "bkg_stat",
                                "type": "staterror",
                                "data": [7.0, 10.0],
                            }
                        ],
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
def fixed_param_spec():
    """Workspace with a fixed parameter via measurement config."""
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
                        "modifiers": [
                            {
                                "name": "alpha",
                                "type": "normsys",
                                "data": {"lo": 0.9, "hi": 1.1},
                            }
                        ],
                    },
                ],
            }
        ],
        "observations": [{"name": "ch", "data": [60.0, 62.0]}],
        "measurements": [
            {
                "name": "m",
                "config": {
                    "poi": "mu",
                    "parameters": [
                        {
                            "name": "alpha",
                            "fixed": True,
                            "inits": [0.5],
                            "bounds": [[-3.0, 3.0]],
                        }
                    ],
                },
            }
        ],
        "version": "1.0.0",
    }
