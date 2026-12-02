#!/usr/bin/env python
"""Province-level script & OOB integrity audit for Magna Europa: Reforged.

Complements state-level auditing (`audit_eu_script_refs.py`) by validating
province IDs and province/state topology invariants across all mod scripts
against the live map (`map/provinces.bmp`, `map/definition.csv`,
`map/adjacencies.csv`, and `history/states/*.txt`).

Checks:
  1. railways          - Dynamic `build_railway` chains: land-only, consecutive
                         adjacency in live `provinces.bmp` + `adjacencies.csv`;
                         `start_province` / `target_province` land-only.
  2. buildings         - `add_building_construction`: explicit province IDs belong
                         to enclosing numeric state scope; coastal buildings on
                         coastal land; land buildings on land provinces.
  3. province_modifiers- `add/remove/set_province_modifier` explicit province IDs
                         belong to enclosing state; `highlight_provinces` paired
                         with explicit `highlight_state_targets` belong to them.
  4. border_wars       - `start_border_war`: attacker/defender states exist and
                         share a live province border.
  5. raids             - `common/raids/*.txt`: explicit target provinces exist,
                         are land, and match paired explicit state targets.
  6. renaming          - `set_province_name` / `reset_province_name`: valid land
                         province and matches enclosing state or `limit` state.
  7. oob               - `history/units/*.txt`: division `location` is valid land
                         (and owned/cored by TAG for 1936/civil-war on-map OOBs);
                         fleet `naval_base` is valid coastal land (on-map OOBs).
  8. boolean_filters   - `every_state` / `all_state` `limit` containing
                         `OR = { is_core_of/has_state_flag ... NOT = { ... } }`
                         without a control/ownership guard (whole-map coring bug).

Usage:
  python tools/province_script_audit.py                  # run all checks
  python tools/province_script_audit.py --only railways,oob
  python tools/province_script_audit.py --json report.json --verbose
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from _modroot import mod_root, repo_root
from pdx_parse import Node, Parser


def _build_adjacency_stdlib(mapdir: Path) -> Dict[int, Set[int]]:
    """Pure-stdlib 24-bit uncompressed BMP + adjacencies.csv fallback."""
    import struct

    rgb2id: Dict[int, int] = {}
    with open(mapdir / "definition.csv", encoding="utf-8", errors="replace") as fh:
        for row in csv.reader(fh, delimiter=";"):
            if row and row[0].isdigit():
                pid = int(row[0])
                key = (int(row[1]) << 16) | (int(row[2]) << 8) | int(row[3])
                rgb2id[key] = pid

    bmp = (mapdir / "provinces.bmp").read_bytes()
    offset = struct.unpack_from("<I", bmp, 10)[0]
    w, h = struct.unpack_from("<ii", bmp, 18)
    bpp = struct.unpack_from("<H", bmp, 28)[0]
    h = abs(h)
    assert bpp == 24, f"Unsupported BMP bpp={bpp}"
    stride = (w * 3 + 3) & ~3

    adj: Dict[int, Set[int]] = {}
    prev_row: Optional[List[int]] = None
    get_id = rgb2id.get
    for y in range(h):
        base = offset + y * stride
        row_bytes = bmp[base : base + w * 3]
        row_ids = [
            get_id((row_bytes[i + 2] << 16) | (row_bytes[i + 1] << 8) | row_bytes[i], -1)
            for i in range(0, w * 3, 3)
        ]
        # Horizontal neighbors
        a = row_ids[0]
        for b in row_ids[1:]:
            if a != b and a > 0 and b > 0:
                adj.setdefault(a, set()).add(b)
                adj.setdefault(b, set()).add(a)
            a = b
        # Vertical neighbors
        if prev_row is not None:
            for a, b in zip(prev_row, row_ids):
                if a != b and a > 0 and b > 0:
                    adj.setdefault(a, set()).add(b)
                    adj.setdefault(b, set()).add(a)
        prev_row = row_ids

    # Add straits from adjacencies.csv
    adj_csv = mapdir / "adjacencies.csv"
    if adj_csv.is_file():
        with open(adj_csv, encoding="utf-8", errors="replace") as fh:
            for row in csv.reader(fh, delimiter=";"):
                if len(row) < 4 or not row[0].isdigit() or not row[1].isdigit():
                    continue
                rtype = row[2].strip().lower()
                if rtype == "impassable":
                    continue
                if rtype == "sea" or row[3].strip() not in ("", "-1"):
                    a, b = int(row[0]), int(row[1])
                    adj.setdefault(a, set()).add(b)
                    adj.setdefault(b, set()).add(a)
    return adj


def _load_adjacency(mapdir: Path) -> Dict[int, Set[int]]:
    try:
        from prov_adjacency import build as build_adjacency

        adj_raw, _ = build_adjacency(str(mapdir))
        return {int(k): {int(n) for n, _ in v} for k, v in adj_raw.items()}
    except ImportError:
        return _build_adjacency_stdlib(mapdir)

COASTAL_BUILDINGS: Set[str] = {
    "naval_base",
    "coastal_bunker",
    "floating_harbor",
}

LAND_PROVINCE_BUILDINGS: Set[str] = {
    "bunker",
    "dam",
    "supply_node",
    "land_facility",
    "air_facility",
    "nuclear_facility",
    "naval_facility",
    "mega_gun_emplacement",
    "stronghold_network",
    "landmark_big_ben",
    "landmark_colosseum",
    "landmark_cristo_redentor",
    "landmark_eiffel_tower",
    "landmark_kremlin",
    "landmark_statue_of_liberty",
    "landmark_taj_mahal",
    "landmark_hagia_sophia",
    "landmark_hofburg_palace",
    "landmark_brandenburg_gate",
}

ALL_CHECKS: Tuple[str, ...] = (
    "railways",
    "buildings",
    "province_modifiers",
    "border_wars",
    "raids",
    "renaming",
    "oob",
    "boolean_filters",
)


@dataclass
class Issue:
    check: str
    file: str
    line: int
    code: str
    message: str


@dataclass
class MapContext:
    mod_dir: Path
    prov_type: Dict[int, str]
    prov_coastal: Dict[int, bool]
    adj: Dict[int, Set[int]]
    state_provs: Dict[int, Set[int]]
    prov_state: Dict[int, int]
    state_owner: Dict[int, str]
    state_cores: Dict[int, Set[str]]
    on_map_tags: Set[str]
    allied_pairs: Set[Tuple[str, str]]
    state_adj: Dict[int, Set[int]]


def _is_int(s: Optional[str]) -> bool:
    return bool(s) and s.isdigit()


def _strip_1939_blocks(txt: str) -> str:
    """Remove 1939.x.x = { ... } blocks so 1936 owners/cores are exact."""
    out: List[str] = []
    i = 0
    while i < len(txt):
        m = re.search(r"\b1939\.\d+\.\d+\s*=\s*\{", txt[i:])
        if not m:
            out.append(txt[i:])
            break
        out.append(txt[i : i + m.start()])
        j = i + m.end()
        depth = 1
        while j < len(txt) and depth > 0:
            if txt[j] == "{":
                depth += 1
            elif txt[j] == "}":
                depth -= 1
            j += 1
        i = j
    return "".join(out)


def load_map_context(
    mod_dir: Path,
    adj_override: Optional[Dict[int, Set[int]]] = None,
) -> MapContext:
    """Load definition.csv, live province adjacency, and 1936 state ownership."""
    prov_type: Dict[int, str] = {}
    prov_coastal: Dict[int, bool] = {}
    def_path = mod_dir / "map" / "definition.csv"
    with open(def_path, encoding="utf-8", errors="replace") as fh:
        for row in csv.reader(fh, delimiter=";"):
            if row and row[0].isdigit():
                pid = int(row[0])
                prov_type[pid] = row[4].strip().lower() if len(row) > 4 else "land"
                prov_coastal[pid] = (
                    row[5].strip().lower() == "true" if len(row) > 5 else False
                )

    if adj_override is not None:
        adj = adj_override
    else:
        adj = _load_adjacency(mod_dir / "map")

    state_provs: Dict[int, Set[int]] = {}
    prov_state: Dict[int, int] = {}
    state_owner: Dict[int, str] = {}
    state_cores: Dict[int, Set[str]] = {}
    on_map_tags: Set[str] = set()

    for f in sorted(glob.glob(str(mod_dir / "history" / "states" / "*.txt"))):
        base = os.path.basename(f)
        m_sid = re.match(r"^(\d+)-", base)
        if not m_sid:
            continue
        sid = int(m_sid.group(1))
        raw = Path(f).read_text(encoding="utf-8-sig", errors="replace")
        raw_no_cmt = re.sub(r"#[^\n]*", "", raw)
        m_p = re.search(r"\bprovinces\s*=\s*\{([^}]*)\}", raw_no_cmt)
        provs = {int(x) for x in re.findall(r"\d+", m_p.group(1))} if m_p else set()
        state_provs[sid] = provs
        for p in provs:
            prov_state[p] = sid

        s1936 = _strip_1939_blocks(raw_no_cmt)
        m_own = re.search(r"\bowner\s*=\s*([A-Z0-9]{3})\b", s1936)
        if m_own:
            owner = m_own.group(1)
            state_owner[sid] = owner
            if owner != "MAP":
                on_map_tags.add(owner)
        cores = set(re.findall(r"\badd_core_of\s*=\s*([A-Z0-9]{3})\b", s1936))
        state_cores[sid] = cores

    # Starting 1936 diplomatic relations (puppets, autonomy subjects, military access)
    allied_pairs: Set[Tuple[str, str]] = set()
    for cf in sorted(glob.glob(str(mod_dir / "history" / "countries" / "*.txt"))):
        base = os.path.basename(cf)
        m_t = re.match(r"^([A-Z0-9]{3})\b", base)
        if not m_t:
            continue
        tag = m_t.group(1)
        raw = Path(cf).read_text(encoding="utf-8-sig", errors="replace")
        s1936 = _strip_1939_blocks(re.sub(r"#[^\n]*", "", raw))
        for other in re.findall(
            r"\b(?:puppet|give_military_access|target)\s*=\s*([A-Z0-9]{3})\b", s1936
        ):
            allied_pairs.add((tag, other))
            allied_pairs.add((other, tag))

    # State adjacency derived from live province adjacency
    state_adj: Dict[int, Set[int]] = {}
    for p, nbrs in adj.items():
        s1 = prov_state.get(p)
        if s1 is None:
            continue
        for q in nbrs:
            s2 = prov_state.get(q)
            if s2 is not None and s2 != s1:
                state_adj.setdefault(s1, set()).add(s2)

    return MapContext(
        mod_dir=mod_dir,
        prov_type=prov_type,
        prov_coastal=prov_coastal,
        adj=adj,
        state_provs=state_provs,
        prov_state=prov_state,
        state_owner=state_owner,
        state_cores=state_cores,
        on_map_tags=on_map_tags,
        allied_pairs=allied_pairs,
        state_adj=state_adj,
    )


def _child_map(node: Node) -> Dict[str, List[Node]]:
    out: Dict[str, List[Node]] = {}
    if node.is_block:
        for ch in node.children:
            out.setdefault(ch.key, []).append(ch)
    return out


def _extract_province_ids_from_value(node: Node) -> List[Tuple[int, int]]:
    """Extract (pid, line) from `province = 123` or `province = { id = 123 ... }`."""
    out: List[Tuple[int, int]] = []
    if not node.is_block:
        if _is_int(node.val):
            out.append((int(node.val), node.line))
    else:
        for ch in node.children:
            if ch.key == "id" and not ch.is_block and _is_int(ch.val):
                out.append((int(ch.val), ch.line))
            elif ch.is_block and not ch.children and _is_int(ch.key):
                out.append((int(ch.key), ch.line))
    return out


def _extract_limit_state_ids(if_node: Node) -> Optional[Set[int]]:
    """If an `if`/`else_if` block's `limit` uniquely pins state(s), return them.

    Recognizes:
      - `limit = { state = 756 }`
      - `limit = { FROM.FROM = { state = 756 } }` (and `FROM = { state = ... }`)
      - `limit = { OR = { state = 1 state = 2 } }`
    Returns None if no unambiguous state pin is found.
    """
    if not if_node.is_block:
        return None
    lim = next((c for c in if_node.children if c.key == "limit" and c.is_block), None)
    if lim is None:
        return None

    states: Set[int] = set()

    def scan(blk: Node, allow_or: bool = True) -> None:
        for ch in blk.children:
            if ch.key == "state" and not ch.is_block and _is_int(ch.val):
                states.add(int(ch.val))
            elif ch.key in ("FROM", "FROM.FROM", "PREV", "AND") and ch.is_block:
                scan(ch, allow_or=allow_or)
            elif ch.key == "OR" and allow_or and ch.is_block:
                # Only treat OR as a state pin if every branch pins a state
                branch_states: Set[int] = set()
                ok = True
                for b in ch.children:
                    if b.key == "state" and not b.is_block and _is_int(b.val):
                        branch_states.add(int(b.val))
                    elif b.key in ("FROM", "FROM.FROM") and b.is_block:
                        sub = [
                            int(x.val)
                            for x in b.children
                            if x.key == "state" and not x.is_block and _is_int(x.val)
                        ]
                        if sub:
                            branch_states.update(sub)
                        else:
                            ok = False
                            break
                    else:
                        ok = False
                        break
                if ok and branch_states:
                    states.update(branch_states)

    scan(lim)
    return states or None


def _is_inside_tooltip_only(ancestors: Sequence[str]) -> bool:
    return any(a in ("effect_tooltip", "custom_effect_tooltip") for a in ancestors)


def audit_script_nodes(
    nodes: List[Node],
    rel_path: str,
    ctx: MapContext,
    enabled: Set[str],
) -> List[Issue]:
    issues: List[Issue] = []

    def walk(
        items: List[Node],
        state_stack: List[Optional[Set[int]]],
        ancestors: List[str],
    ) -> None:
        for n in items:
            # --- 1. Dynamic build_railway ---
            if "railways" in enabled and n.key == "build_railway" and n.is_block:
                cmap = _child_map(n)
                for pkey in ("start_province", "target_province"):
                    for pn in cmap.get(pkey, []):
                        if not pn.is_block and _is_int(pn.val):
                            pid = int(pn.val)
                            pt = ctx.prov_type.get(pid)
                            if pt != "land":
                                issues.append(
                                    Issue(
                                        "railways",
                                        rel_path,
                                        pn.line,
                                        "RAIL_NON_LAND_ENDPOINT",
                                        f"build_railway {pkey}={pid} has type={pt!r} (expected 'land')",
                                    )
                                )
                for path_node in cmap.get("path", []):
                    if path_node.is_block:
                        chain = [
                            int(c.key)
                            for c in path_node.children
                            if c.is_block and not c.children and _is_int(c.key)
                        ]
                        for pid in chain:
                            pt = ctx.prov_type.get(pid)
                            if pt != "land":
                                issues.append(
                                    Issue(
                                        "railways",
                                        rel_path,
                                        path_node.line,
                                        "RAIL_NON_LAND_PATH",
                                        f"build_railway path contains non-land province {pid} (type={pt!r})",
                                    )
                                )
                        for a, b in zip(chain, chain[1:]):
                            if a == b:
                                issues.append(
                                    Issue(
                                        "railways",
                                        rel_path,
                                        path_node.line,
                                        "RAIL_DUPLICATE_HOP",
                                        f"build_railway path repeats consecutive province {a}",
                                    )
                                )
                            elif b not in ctx.adj.get(a, set()):
                                issues.append(
                                    Issue(
                                        "railways",
                                        rel_path,
                                        path_node.line,
                                        "RAIL_CHAIN_BREAK",
                                        f"build_railway path hop {a} -> {b} is not adjacent in provinces.bmp/adjacencies.csv",
                                    )
                                )

            # --- 2. add_building_construction ---
            if (
                "buildings" in enabled
                and n.key == "add_building_construction"
                and n.is_block
            ):
                cmap = _child_map(n)
                btype = (
                    cmap["type"][0].val
                    if "type" in cmap and not cmap["type"][0].is_block
                    else None
                )
                enclosing_states = next(
                    (s for s in reversed(state_stack) if s is not None), None
                )
                for pnode in cmap.get("province", []):
                    for pid, pline in _extract_province_ids_from_value(pnode):
                        pt = ctx.prov_type.get(pid)
                        if pt is None:
                            issues.append(
                                Issue(
                                    "buildings",
                                    rel_path,
                                    pline,
                                    "BLDG_UNKNOWN_PROV",
                                    f"add_building_construction ({btype}) targets unknown province {pid}",
                                )
                            )
                            continue
                        if btype in COASTAL_BUILDINGS:
                            if pt != "land" or not ctx.prov_coastal.get(pid, False):
                                issues.append(
                                    Issue(
                                        "buildings",
                                        rel_path,
                                        pline,
                                        "BLDG_NON_COASTAL",
                                        f"coastal building {btype} targets non-coastal province {pid} (type={pt}, coastal={ctx.prov_coastal.get(pid)})",
                                    )
                                )
                        elif btype in LAND_PROVINCE_BUILDINGS and pt != "land":
                            issues.append(
                                Issue(
                                    "buildings",
                                    rel_path,
                                    pline,
                                    "BLDG_NON_LAND",
                                    f"land building {btype} targets non-land province {pid} (type={pt})",
                                )
                            )
                        if enclosing_states is not None:
                            actual_sid = ctx.prov_state.get(pid)
                            if actual_sid not in enclosing_states:
                                issues.append(
                                    Issue(
                                        "buildings",
                                        rel_path,
                                        pline,
                                        "BLDG_CROSS_STATE",
                                        f"building {btype} in state scope {sorted(enclosing_states)} targets province {pid} in state {actual_sid}",
                                    )
                                )

            # --- 3. Province modifiers & highlight_states ---
            if (
                "province_modifiers" in enabled
                and n.key
                in (
                    "add_province_modifier",
                    "remove_province_modifier",
                    "set_province_modifier",
                )
                and n.is_block
            ):
                cmap = _child_map(n)
                enclosing_states = next(
                    (s for s in reversed(state_stack) if s is not None), None
                )
                for pnode in cmap.get("province", []):
                    for pid, pline in _extract_province_ids_from_value(pnode):
                        pt = ctx.prov_type.get(pid)
                        if pt != "land":
                            issues.append(
                                Issue(
                                    "province_modifiers",
                                    rel_path,
                                    pline,
                                    "PMOD_NON_LAND",
                                    f"{n.key} targets non-land province {pid} (type={pt!r})",
                                )
                            )
                        elif enclosing_states is not None:
                            actual_sid = ctx.prov_state.get(pid)
                            if actual_sid not in enclosing_states:
                                issues.append(
                                    Issue(
                                        "province_modifiers",
                                        rel_path,
                                        pline,
                                        "PMOD_CROSS_STATE",
                                        f"{n.key} in state scope {sorted(enclosing_states)} targets province {pid} in state {actual_sid}",
                                    )
                                )

            if (
                "province_modifiers" in enabled
                and n.key == "highlight_states"
                and n.is_block
            ):
                cmap = _child_map(n)
                target_states: Set[int] = set()
                for tnode in cmap.get("highlight_state_targets", []):
                    if tnode.is_block:
                        for ch in tnode.children:
                            if ch.key == "state" and not ch.is_block and _is_int(ch.val):
                                target_states.add(int(ch.val))
                for hp in cmap.get("highlight_provinces", []):
                    if hp.is_block:
                        for ch in hp.children:
                            if ch.is_block and not ch.children and _is_int(ch.key):
                                pid = int(ch.key)
                                if pid not in ctx.prov_type:
                                    issues.append(
                                        Issue(
                                            "province_modifiers",
                                            rel_path,
                                            ch.line,
                                            "HIGHLIGHT_UNKNOWN_PROV",
                                            f"highlight_provinces references unknown province {pid}",
                                        )
                                    )
                                elif target_states:
                                    actual_sid = ctx.prov_state.get(pid)
                                    target_owners = {
                                        ctx.state_owner.get(s)
                                        for s in target_states
                                        if ctx.state_owner.get(s)
                                    }
                                    actual_owner = (
                                        ctx.state_owner.get(actual_sid)
                                        if actual_sid is not None
                                        else None
                                    )
                                    # Allow highlighting extra provinces in the same country (e.g. CZE fort provinces in 486 alongside Sudetenland states),
                                    # but flag unmigrated vanilla IDs landing in unrelated foreign countries.
                                    if (
                                        actual_sid not in target_states
                                        and actual_owner not in target_owners
                                    ):
                                        issues.append(
                                            Issue(
                                                "province_modifiers",
                                                rel_path,
                                                ch.line,
                                                "HIGHLIGHT_CROSS_STATE",
                                                f"highlight_provinces includes {pid} (state {actual_sid}, owner={actual_owner}) outside highlight_state_targets {sorted(target_states)} (owners={sorted(target_owners)})",
                                            )
                                        )

            # --- 4. start_border_war ---
            if "border_wars" in enabled and n.key == "start_border_war" and n.is_block:
                cmap = _child_map(n)
                s_att = s_def = None
                for side_key in ("attacker", "defender"):
                    for sn in cmap.get(side_key, []):
                        if sn.is_block:
                            for ch in sn.children:
                                if (
                                    ch.key == "state"
                                    and not ch.is_block
                                    and _is_int(ch.val)
                                ):
                                    if side_key == "attacker":
                                        s_att = int(ch.val)
                                    else:
                                        s_def = int(ch.val)
                if s_att is not None and s_def is not None:
                    if s_att not in ctx.state_provs or s_def not in ctx.state_provs:
                        issues.append(
                            Issue(
                                "border_wars",
                                rel_path,
                                n.line,
                                "BORDER_WAR_UNKNOWN_STATE",
                                f"start_border_war references missing state ({s_att} vs {s_def})",
                            )
                        )
                    elif s_def not in ctx.state_adj.get(s_att, set()):
                        issues.append(
                            Issue(
                                "border_wars",
                                rel_path,
                                n.line,
                                "BORDER_WAR_NON_ADJACENT",
                                f"start_border_war states {s_att} and {s_def} do not share a border",
                            )
                        )

            # --- 6. Province renaming (set_province_name / reset_province_name) ---
            if "renaming" in enabled:
                enclosing_states = next(
                    (s for s in reversed(state_stack) if s is not None), None
                )
                if n.key == "set_province_name" and n.is_block:
                    for ch in n.children:
                        if ch.key == "id" and not ch.is_block and _is_int(ch.val):
                            pid = int(ch.val)
                            pt = ctx.prov_type.get(pid)
                            if pt != "land":
                                issues.append(
                                    Issue(
                                        "renaming",
                                        rel_path,
                                        ch.line,
                                        "RENAME_NON_LAND_PROV",
                                        f"set_province_name targets non-land province {pid} (type={pt!r})",
                                    )
                                )
                            elif enclosing_states is not None:
                                actual_sid = ctx.prov_state.get(pid)
                                if actual_sid not in enclosing_states:
                                    issues.append(
                                        Issue(
                                            "renaming",
                                            rel_path,
                                            ch.line,
                                            "RENAME_CROSS_STATE",
                                            f"set_province_name id={pid} (state {actual_sid}) inside state-pinned scope {sorted(enclosing_states)}",
                                        )
                                    )
                elif (
                    n.key == "reset_province_name"
                    and not n.is_block
                    and _is_int(n.val)
                ):
                    pid = int(n.val)
                    pt = ctx.prov_type.get(pid)
                    if pt != "land":
                        issues.append(
                            Issue(
                                "renaming",
                                rel_path,
                                n.line,
                                "RENAME_NON_LAND_PROV",
                                f"reset_province_name targets non-land province {pid} (type={pt!r})",
                            )
                        )
                    elif enclosing_states is not None:
                        actual_sid = ctx.prov_state.get(pid)
                        if actual_sid not in enclosing_states:
                            issues.append(
                                Issue(
                                    "renaming",
                                    rel_path,
                                    n.line,
                                    "RENAME_CROSS_STATE",
                                    f"reset_province_name={pid} (state {actual_sid}) inside state-pinned scope {sorted(enclosing_states)}",
                                )
                            )

            # --- 8. Boolean filter trap (OR{ is_core_of/has_state_flag + NOT{...} } in every_state/all_state limit) ---
            if (
                "boolean_filters" in enabled
                and n.key == "OR"
                and n.is_block
                and ancestors
                and ancestors[-1] in ("limit", "NOT")
                and any(
                    a in ("every_state", "all_state", "random_state", "any_state")
                    for a in ancestors[-4:]
                )
            ):
                child_keys = {c.key for c in n.children}
                has_not = "NOT" in child_keys
                has_pos_tag = bool(
                    child_keys & {"is_core_of", "has_state_flag", "region"}
                )
                has_guard = bool(
                    child_keys
                    & {
                        "is_controlled_by",
                        "is_owned_by",
                        "is_owned_and_controlled_by",
                        "controller",
                        "owner",
                        "is_controlled_by_ROOT_or_ally",
                        "is_controlled_by_ROOT_or_subject",
                        "state",
                        "is_in_home_area",
                    }
                )
                # Exclude legitimate `OR = { NOT = { ... } ... }` only when there is a positive state/core selector alongside NOT without guard
                if has_not and has_pos_tag and not has_guard:
                    issues.append(
                        Issue(
                            "boolean_filters",
                            rel_path,
                            n.line,
                            "OR_WITH_NOT_STATE_FILTER",
                            f"suspicious OR block combining {sorted(child_keys & {'is_core_of', 'has_state_flag', 'region'})} with NOT inside state iterator (possible inverted whole-map filter)",
                        )
                    )

            # Recurse into child blocks, updating state scope stack
            if n.is_block and n.children:
                pushed_state: Optional[Set[int]] = None
                clear_state = False
                if _is_int(n.key) and int(n.key) in ctx.state_provs:
                    # Numeric state scope: `399 = { ... }` (avoid random_list weight buckets like `10 = { ... }`!)
                    if not ancestors or ancestors[-1] != "random_list":
                        pushed_state = {int(n.key)}
                elif n.key in ("if", "else_if"):
                    pinned = _extract_limit_state_ids(n)
                    if pinned is not None:
                        pushed_state = pinned
                elif n.key in (
                    "every_state",
                    "any_state",
                    "all_state",
                    "random_state",
                    "every_owned_state",
                    "every_controlled_state",
                    "random_owned_state",
                    "random_owned_controlled_state",
                    "random_core_state",
                    "every_core_state",
                    "owner",
                    "controller",
                    "ROOT",
                ):
                    clear_state = True

                next_stack = list(state_stack)
                if clear_state:
                    next_stack.append(None)
                elif pushed_state is not None:
                    next_stack.append(pushed_state)
                walk(n.children, next_stack, ancestors + [n.key])

    walk(nodes, [], [])
    return issues


def audit_raids(ctx: MapContext) -> List[Issue]:
    issues: List[Issue] = []
    raids_dir = ctx.mod_dir / "common" / "raids"
    if not raids_dir.is_dir():
        return issues

    for f in sorted(glob.glob(str(raids_dir / "*.txt"))):
        rel = os.path.relpath(f, ctx.mod_dir).replace("\\", "/")
        txt = Path(f).read_text(encoding="utf-8-sig", errors="replace")
        nodes = Parser(txt).parse()

        def check_raid(raid_node: Node) -> None:
            if not raid_node.is_block:
                return
            # Collect explicit visible/available state scopes and explicit target_loc province
            explicit_states: Set[int] = set()
            target_provs: List[Tuple[int, int]] = []

            def collect_states(blk: Node) -> None:
                for ch in blk.children:
                    if ch.is_block and _is_int(ch.key) and int(ch.key) in ctx.state_provs:
                        explicit_states.add(int(ch.key))
                    elif ch.key == "state" and not ch.is_block and _is_int(ch.val):
                        explicit_states.add(int(ch.val))
                    elif ch.is_block:
                        collect_states(ch)

            def collect_provs(blk: Node) -> None:
                for ch in blk.children:
                    if ch.key == "province" and not ch.is_block and _is_int(ch.val):
                        target_provs.append((int(ch.val), ch.line))
                    elif ch.is_block:
                        collect_provs(ch)

            cmap = _child_map(raid_node)
            for k in ("visible", "available", "target_loc"):
                for bn in cmap.get(k, []):
                    if bn.is_block:
                        collect_states(bn)
            for bn in cmap.get("target_loc", []):
                if bn.is_block:
                    collect_provs(bn)

            for pid, pline in target_provs:
                pt = ctx.prov_type.get(pid)
                if pt != "land":
                    issues.append(
                        Issue(
                            "raids",
                            rel,
                            pline,
                            "RAID_NON_LAND_PROV",
                            f"raid {raid_node.key} target province {pid} has type={pt!r}",
                        )
                    )
                elif explicit_states:
                    actual_sid = ctx.prov_state.get(pid)
                    if actual_sid not in explicit_states:
                        issues.append(
                            Issue(
                                "raids",
                                rel,
                                pline,
                                "RAID_STATE_PROV_MISMATCH",
                                f"raid {raid_node.key} target province {pid} (state {actual_sid}) does not belong to visible/target state(s) {sorted(explicit_states)}",
                            )
                        )

        for top in nodes:
            if top.key == "types" and top.is_block:
                for raid_node in top.children:
                    check_raid(raid_node)
    return issues


def audit_oob(ctx: MapContext, include_1939_ownership: bool = False) -> List[Issue]:
    issues: List[Issue] = []
    units_dir = ctx.mod_dir / "history" / "units"
    if not units_dir.is_dir():
        return issues

    for f in sorted(glob.glob(str(units_dir / "*.txt"))):
        base = os.path.basename(f)
        rel = os.path.relpath(f, ctx.mod_dir).replace("\\", "/")
        m_tag = re.match(r"^([A-Z]{3})_", base)
        tag = m_tag.group(1) if m_tag else None
        is_1939 = "_1939" in base
        is_civil_war = "civil_war" in base.lower()
        is_1936 = "_1936" in base
        is_on_map_tag = tag in ctx.on_map_tags if tag else False

        # Skip off-map country OOBs completely (e.g. JAP/AST/CHI legacy files)
        if tag and not is_on_map_tag:
            continue

        txt = Path(f).read_text(encoding="utf-8-sig", errors="replace")
        nodes = Parser(txt).parse()

        def walk_oob(items: List[Node], parent_key: str = "") -> None:
            for n in items:
                if n.key == "division" and n.is_block:
                    for ch in n.children:
                        if ch.key == "location" and not ch.is_block and _is_int(ch.val):
                            pid = int(ch.val)
                            pt = ctx.prov_type.get(pid)
                            if pt != "land":
                                issues.append(
                                    Issue(
                                        "oob",
                                        rel,
                                        ch.line,
                                        "OOB_DIV_NON_LAND",
                                        f"division location={pid} has type={pt!r} (expected 'land')",
                                    )
                                )
                            elif tag and (
                                is_1936
                                or is_civil_war
                                or (include_1939_ownership and is_1939)
                            ):
                                sid = ctx.prov_state.get(pid)
                                owner = ctx.state_owner.get(sid) if sid else None
                                cores = ctx.state_cores.get(sid, set()) if sid else set()
                                if is_civil_war:
                                    valid = (
                                        owner == tag
                                        or tag in cores
                                        or (owner is not None and (tag, owner) in ctx.allied_pairs)
                                    )
                                else:
                                    valid = owner == tag or (
                                        owner is not None and (tag, owner) in ctx.allied_pairs
                                    )
                                if not valid:
                                    issues.append(
                                        Issue(
                                            "oob",
                                            rel,
                                            ch.line,
                                            "OOB_DIV_FOREIGN_LOC",
                                            f"{tag} division spawns at province {pid} (state {sid}, owner={owner})",
                                        )
                                    )
                elif n.key == "fleet" and n.is_block:
                    for ch in n.children:
                        if ch.key == "naval_base" and not ch.is_block and _is_int(ch.val):
                            pid = int(ch.val)
                            pt = ctx.prov_type.get(pid)
                            coastal = ctx.prov_coastal.get(pid, False)
                            if pt != "land" or not coastal:
                                issues.append(
                                    Issue(
                                        "oob",
                                        rel,
                                        ch.line,
                                        "OOB_FLEET_BAD_BASE",
                                        f"fleet naval_base={pid} is not a coastal land province (type={pt!r}, coastal={coastal})",
                                    )
                                )
                if n.is_block and n.children:
                    walk_oob(n.children, n.key)

        walk_oob(nodes)
    return issues


def run_audit(
    mod_dir: Path,
    checks: Optional[Iterable[str]] = None,
    include_1939_oob_ownership: bool = False,
    adj_override: Optional[Dict[int, Set[int]]] = None,
) -> Tuple[List[Issue], Dict[str, int]]:
    enabled = set(checks) if checks is not None else set(ALL_CHECKS)
    ctx = load_map_context(mod_dir, adj_override=adj_override)
    issues: List[Issue] = []

    script_checks = enabled & {
        "railways",
        "buildings",
        "province_modifiers",
        "border_wars",
        "renaming",
        "boolean_filters",
    }
    if script_checks:
        scan_dirs = [
            mod_dir / "common" / "national_focus",
            mod_dir / "common" / "decisions",
            mod_dir / "common" / "on_actions",
            mod_dir / "common" / "scripted_effects",
            mod_dir / "common" / "scripted_triggers",
            mod_dir / "events",
        ]
        for sdir in scan_dirs:
            if not sdir.is_dir():
                continue
            for f in sorted(glob.glob(str(sdir / "**" / "*.txt"), recursive=True)):
                rel = os.path.relpath(f, mod_dir).replace("\\", "/")
                txt = Path(f).read_text(encoding="utf-8-sig", errors="replace")
                nodes = Parser(txt).parse()
                issues.extend(audit_script_nodes(nodes, rel, ctx, script_checks))

    if "raids" in enabled:
        issues.extend(audit_raids(ctx))

    if "oob" in enabled:
        issues.extend(audit_oob(ctx, include_1939_ownership=include_1939_oob_ownership))

    counts = {c: 0 for c in ALL_CHECKS if c in enabled}
    for iss in issues:
        counts[iss.check] = counts.get(iss.check, 0) + 1
    return issues, counts


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Province-level script & OOB integrity audit against live map data."
    )
    ap.add_argument(
        "--mod",
        default=None,
        help="Mod root directory (default: auto-detected mods/Magna-Europa/)",
    )
    ap.add_argument(
        "--only",
        default=None,
        help=f"Comma-separated subset of checks ({','.join(ALL_CHECKS)})",
    )
    ap.add_argument(
        "--include-1939-oob-ownership",
        action="store_true",
        help="Also enforce country ownership on 1939 land OOBs (reports legacy off-map leftovers)",
    )
    ap.add_argument("--json", dest="json_out", default=None, help="Write JSON report")
    ap.add_argument("--verbose", action="store_true", help="Print every issue")
    args = ap.parse_args(argv)

    mod_dir = Path(args.mod) if args.mod else Path(mod_root())
    checks = (
        [c.strip() for c in args.only.split(",") if c.strip()]
        if args.only
        else list(ALL_CHECKS)
    )
    unknown = [c for c in checks if c not in ALL_CHECKS]
    if unknown:
        print(f"Unknown check(s): {unknown}", file=sys.stderr)
        return 2

    issues, counts = run_audit(
        mod_dir,
        checks=checks,
        include_1939_oob_ownership=args.include_1939_oob_ownership,
    )

    print("Province-level script audit summary:")
    for c in checks:
        print(f"  {c:20s}: {counts.get(c, 0)}")
    print(f"  {'TOTAL':20s}: {len(issues)}")

    limit = len(issues) if args.verbose else 30
    for iss in issues[:limit]:
        print(f"  [{iss.check}:{iss.code}] {iss.file}:{iss.line} - {iss.message}")
    if len(issues) > limit:
        print(f"  ... ({len(issues) - limit} more; pass --verbose to show all)")

    if args.json_out:
        out_path = Path(args.json_out)
        if not out_path.is_absolute():
            out_path = Path(repo_root()) / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {"counts": counts, "total": len(issues), "issues": [asdict(i) for i in issues]},
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"Wrote JSON report: {out_path}")

    return 1 if issues else 0


if __name__ == "__main__":
    sys.exit(main())
