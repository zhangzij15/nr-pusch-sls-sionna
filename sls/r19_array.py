"""Dual-polarized receive panels for the Rel-19 uplink simulator."""

from numbers import Integral


# PanelArray uses (rows, columns). Within a polarization Sionna stores
# consecutive rows first, so the spatial FFT uses (columns, rows).
_PANELS = {32: (4, 4, 2), 64: (8, 4, 2), 128: (8, 8, 2), 256: (16, 8, 2)}
RX_ANTENNAS = tuple(_PANELS)


def rx_panel(num_rx_ant):
    """Return (rows, columns, polarizations) for the total ports per sector."""
    if isinstance(num_rx_ant, bool) or not isinstance(num_rx_ant, Integral) or num_rx_ant not in _PANELS:
        raise ValueError(f"num_rx_ant must be one of {RX_ANTENNAS}")
    return _PANELS[num_rx_ant]


def rx_signature(num_rx_ant):
    """Keep the original 256R signature layout for archived experiments."""
    rx_panel(num_rx_ant)
    return [] if num_rx_ant == 256 else [f"rx={num_rx_ant}"]


def channel_rx_ant(channel):
    """Check the channel instance against its metadata, allowing legacy channels."""
    meta = getattr(channel, "meta", None)
    panel = meta.get("rx_panel") if isinstance(meta, dict) else None
    ports = getattr(channel, "num_rx_ant", None)
    if ports is None:
        return recorded_rx_ant({}, {"channel": meta}) if panel is not None else 256
    expected = rx_panel(ports)
    if panel is not None and tuple(panel) != expected:
        raise ValueError("Channel rx_panel does not match num_rx_ant")
    return int(ports)


def recorded_rx_ant(config, row=None):
    """Resolve port count and check panel metadata across manifests and channel draws."""
    network = config.get("network", {})
    channel = row.get("channel", {}) if row is not None else {}
    if not isinstance(network, dict) or not isinstance(channel, dict):
        raise ValueError("Expected network and channel metadata objects")
    sizes = []
    if "num_rx_ant" in network:
        rx_panel(network["num_rx_ant"])
        sizes.append(network["num_rx_ant"])
    for obj, key in ((config, "bs_panel"), (channel, "rx_panel")):
        if key not in obj:
            continue
        panel = obj[key]
        if (not isinstance(panel, (list, tuple)) or len(panel) != 3
                or any(type(v) is not int for v in panel) or tuple(panel) not in _PANELS.values()):
            raise ValueError(f"Unsupported {key} in simulation metadata")
        sizes.append(panel[0] * panel[1] * panel[2])
    if len(set(sizes)) > 1:
        raise ValueError("Inconsistent receive panel and num_rx_ant")
    return sizes[0] if sizes else 256
