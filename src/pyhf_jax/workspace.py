from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModifierSpec:
    name: str
    modifier_type: str
    data: dict[str, Any] | list[float] | None


@dataclass(frozen=True)
class SampleSpec:
    name: str
    nominal_data: list[float]
    modifiers: list[ModifierSpec]


@dataclass(frozen=True)
class ChannelSpec:
    name: str
    samples: list[SampleSpec]


@dataclass(frozen=True)
class ParameterConfig:
    name: str
    inits: list[float] | None = None
    bounds: list[list[float]] | None = None
    fixed: bool = False
    sigmas: list[float] | None = None


@dataclass(frozen=True)
class MeasurementSpec:
    name: str
    poi: str
    parameters: list[ParameterConfig] = field(default_factory=list)


@dataclass(frozen=True)
class WorkspaceSpec:
    channels: list[ChannelSpec]
    observations: dict[str, list[float]]
    measurements: list[MeasurementSpec]
    version: str


def load_workspace(spec: dict[str, Any]) -> WorkspaceSpec:
    """Parse a pyhf workspace JSON dict into a WorkspaceSpec."""
    channels = [
        ChannelSpec(
            name=ch["name"],
            samples=[
                SampleSpec(
                    name=s["name"],
                    nominal_data=s["data"],
                    modifiers=[
                        ModifierSpec(
                            name=m["name"],
                            modifier_type=m["type"],
                            data=m.get("data"),
                        )
                        for m in s["modifiers"]
                    ],
                )
                for s in ch["samples"]
            ],
        )
        for ch in spec["channels"]
    ]

    observations = {obs["name"]: obs["data"] for obs in spec["observations"]}

    measurements = [
        MeasurementSpec(
            name=m["name"],
            poi=m["config"]["poi"],
            parameters=[
                ParameterConfig(
                    name=p["name"],
                    inits=p.get("inits"),
                    bounds=p.get("bounds"),
                    fixed=p.get("fixed", False),
                    sigmas=p.get("sigmas"),
                )
                for p in m["config"].get("parameters", [])
            ],
        )
        for m in spec["measurements"]
    ]

    return WorkspaceSpec(
        channels=channels,
        observations=observations,
        measurements=measurements,
        version=spec["version"],
    )


def load_workspace_from_file(path: str | Path) -> WorkspaceSpec:
    """Load a pyhf workspace from a JSON file."""
    with Path(path).open() as f:
        spec = json.load(f)
    return load_workspace(spec)


def get_measurement(
    ws: WorkspaceSpec,
    name: str | None = None,
    index: int = 0,
) -> MeasurementSpec:
    """Get a measurement from the workspace by name or index."""
    if name is not None:
        for m in ws.measurements:
            if m.name == name:
                return m
        msg = f"Measurement '{name}' not found"
        raise ValueError(msg)
    return ws.measurements[index]
