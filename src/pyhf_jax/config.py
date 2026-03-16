from __future__ import annotations


class ModelConfig:
    """Configuration and metadata for a HistFactoryModel.

    Provides parameter introspection, default values, and structural
    information about the model. Accessible via ``model.config``.
    """

    def __init__(
        self,
        *,
        par_names: list[str],
        poi_name: str,
        channels: list[str],
        samples: list[str],
        modifiers: list[tuple[str, str]],
        channel_nbins: dict[str, int],
        suggested_init: dict[str, float],
        suggested_bounds: dict[str, tuple[float, float]],
        suggested_fixed: dict[str, bool],
        par_modifier_types: dict[str, str],
        par_constrained: dict[str, bool],
    ) -> None:
        self._par_names = tuple(par_names)
        self._poi_name = poi_name
        self._channels = tuple(channels)
        self._samples = tuple(samples)
        self._modifiers = tuple(modifiers)
        self._channel_nbins = dict(channel_nbins)
        self._suggested_init = dict(suggested_init)
        self._suggested_bounds = dict(suggested_bounds)
        self._suggested_fixed = dict(suggested_fixed)
        self._par_modifier_types = dict(par_modifier_types)
        self._par_constrained = dict(par_constrained)

    # -- Identity-based hash/eq for NNX/JIT safety --
    # ModelConfig is stored on nnx.Module as a static attribute.
    # Identity comparison avoids issues with unhashable internals.

    def __hash__(self) -> int:
        return id(self)

    def __eq__(self, other: object) -> bool:
        return self is other

    # -- Parameter introspection --

    @property
    def par_names(self) -> list[str]:
        """Sorted names of all model parameters."""
        return list(self._par_names)

    @property
    def poi_name(self) -> str:
        """Name of the parameter of interest."""
        return self._poi_name

    # -- Structural introspection --

    @property
    def channels(self) -> list[str]:
        """Channel names in sorted order."""
        return list(self._channels)

    @property
    def samples(self) -> list[str]:
        """Unique sample names in sorted order."""
        return list(self._samples)

    @property
    def modifiers(self) -> list[tuple[str, str]]:
        """Unique (modifier_name, modifier_type) pairs in sorted order."""
        return list(self._modifiers)

    @property
    def channel_nbins(self) -> dict[str, int]:
        """Number of bins per channel."""
        return dict(self._channel_nbins)

    @property
    def nbins(self) -> int:
        """Total number of bins across all channels."""
        return sum(self._channel_nbins.values())

    # -- Suggested defaults --

    def suggested_init(self) -> dict[str, float]:
        """Default initial values for all parameters."""
        return dict(self._suggested_init)

    def suggested_bounds(self) -> dict[str, tuple[float, float]]:
        """Default bounds for all parameters."""
        return dict(self._suggested_bounds)

    def suggested_fixed(self) -> dict[str, bool]:
        """Default fixed flags for all parameters."""
        return dict(self._suggested_fixed)

    # -- Display --

    def __repr__(self) -> str:
        lines = ["ModelConfig"]

        # Channels
        ch_parts = [
            f"{ch} ({n} {'bin' if n == 1 else 'bins'})"
            for ch, n in ((ch, self._channel_nbins[ch]) for ch in self._channels)
        ]
        lines.append(f"  Channels ({len(self._channels)}): {', '.join(ch_parts)}")

        # Samples
        lines.append(
            f"  Samples ({len(self._samples)}):  {', '.join(self._samples)}"
        )

        # POI
        lines.append(f"  POI: {self._poi_name}")

        # Parameters table
        lines.append("")
        lines.append(f"  Parameters ({len(self._par_names)}):")

        headers = ("Name", "Type", "Init", "Bounds", "Constrained", "Fixed")
        rows = []
        for name in self._par_names:
            mod_type = self._par_modifier_types[name]
            init = f"{self._suggested_init[name]:.4g}"
            lo, hi = self._suggested_bounds[name]
            bounds = f"({lo:.4g}, {hi:.4g})"
            constrained = "Yes" if self._par_constrained[name] else "No"
            fixed = "Yes" if self._suggested_fixed[name] else "No"
            rows.append((name, mod_type, init, bounds, constrained, fixed))

        widths = [len(h) for h in headers]
        for row in rows:
            for i, cell in enumerate(row):
                widths[i] = max(widths[i], len(cell))

        header_line = "    " + "  ".join(
            h.ljust(widths[i]) for i, h in enumerate(headers)
        )
        separator = "    " + "  ".join("─" * w for w in widths)
        lines.append(header_line)
        lines.append(separator)

        for row in rows:
            line = "    " + "  ".join(
                cell.ljust(widths[i]) for i, cell in enumerate(row)
            )
            lines.append(line)

        return "\n".join(lines)
