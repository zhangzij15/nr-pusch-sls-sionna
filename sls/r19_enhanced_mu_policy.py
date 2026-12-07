"""Grant rules for one R19 sector/band/uplink slot with enhanced Type-2 DM-RS."""

import argparse
import json
from numbers import Integral


MAX_UES_PER_BAND = 6
MAX_LAYERS_PER_BAND = 24

# TS 38.212 Tables 7.3.1.1.2-62 to -65, DCI format 0_1.
# All rows here have two front-loaded symbols and three CDM groups without data.
_PORTS_BY_DCI = {
    1: dict(zip((*range(12, 24), *range(40, 52)), ((p,) for p in range(24)), strict=True)),
    2: dict(zip((*range(7, 13), *range(25, 31)), ((p, p + 1) for p in range(0, 24, 2)), strict=True)),
    3: {
        3: (0, 1, 6), 4: (2, 3, 8), 5: (4, 5, 10),
        12: (7, 12, 13), 13: (9, 14, 15), 14: (11, 16, 17),
        15: (9, 18, 19), 16: (18, 19, 20), 17: (21, 22, 23),
    },
    4: {
        2: (0, 1, 6, 7), 3: (2, 3, 8, 9), 4: (4, 5, 10, 11),
        5: (12, 13, 18, 19), 6: (14, 15, 20, 21), 7: (16, 17, 22, 23),
    },
}
_OPTIONS = {rank: {ports: (dci, sum(1 << p for p in ports)) for dci, ports in rows.items()}
            for rank, rows in _PORTS_BY_DCI.items()}


def allocate_dmrs_ports(ranks, *, reserved=None):
    """Return a legal ordered port tuple per UE, or None if HARQ prevents a fit.

    List the rank of every UE on the shared band, including HARQ retries.
    `reserved` maps retry positions in that list to their exact original ports.
    Invalid requested ranks or conflicting reservations raise ValueError.
    """
    ranks = tuple(ranks)
    if len(ranks) > MAX_UES_PER_BAND:
        raise ValueError(f"At most {MAX_UES_PER_BAND} UEs share a grant")
    if any(isinstance(rank, bool) or not isinstance(rank, Integral) or rank not in _OPTIONS for rank in ranks):
        raise ValueError("Every scheduled UE must have rank 1 to 4")
    if sum(ranks) > MAX_LAYERS_PER_BAND:
        raise ValueError(f"At most {MAX_LAYERS_PER_BAND} layers share a grant")

    allocated = [None] * len(ranks)
    occupied = 0
    for ue, ports in (reserved or {}).items():
        if isinstance(ue, bool) or not isinstance(ue, Integral) or not 0 <= ue < len(ranks):
            raise ValueError("HARQ UE index is outside the grant")
        ports = tuple(ports)
        if (any(isinstance(p, bool) or not isinstance(p, Integral) for p in ports)
                or ports not in _OPTIONS[ranks[ue]]):
            raise ValueError("HARQ ports are not a legal enhanced Type-2 allocation for the original rank")
        _, mask = _OPTIONS[ranks[ue]][ports]
        if mask & occupied:
            raise ValueError("HARQ port reservations overlap")
        occupied |= mask
        allocated[ue] = ports

    pending = sorted((ue for ue in range(len(ranks)) if allocated[ue] is None), key=lambda ue: -ranks[ue])

    def place(index, occupied):
        if index == len(pending):
            return True
        ue = pending[index]
        for ports, (_, mask) in _OPTIONS[ranks[ue]].items():
            if not mask & occupied:
                allocated[ue] = ports
                if place(index + 1, occupied | mask):
                    return True
        return False

    return tuple(allocated) if place(0, occupied) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ranks", nargs="+", type=int, help="one rank per UE on the same band and slot")
    args = parser.parse_args()
    try:
        ports = allocate_dmrs_ports(args.ranks)
    except ValueError as error:
        parser.error(str(error))
    if ports is None:
        parser.error("No disjoint allocation exists for these ranks")
    grants = [dict(rank=rank, antenna_ports_field=_OPTIONS[rank][assigned][0], dmrs_ports=assigned)
              for rank, assigned in zip(args.ranks, ports, strict=True)]
    print(json.dumps(dict(ues=len(grants), total_layers=sum(args.ranks), grants=grants), indent=2))


if __name__ == "__main__":
    main()
