#!/usr/bin/env python
"""Unit tests for tools/province_script_audit.py."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import province_script_audit as psa  # noqa: E402


def _make_mini_mod(root: Path) -> Path:
    """Create a minimal synthetic mod tree with 3 states, 6 land + 1 lake + 1 sea prov."""
    (root / "map").mkdir(parents=True, exist_ok=True)
    (root / "history" / "states").mkdir(parents=True, exist_ok=True)
    (root / "history" / "countries").mkdir(parents=True, exist_ok=True)
    (root / "history" / "units").mkdir(parents=True, exist_ok=True)
    for sub in (
        "common/national_focus",
        "common/decisions",
        "common/on_actions",
        "common/scripted_effects",
        "common/scripted_triggers",
        "common/raids",
        "events",
    ):
        (root / sub).mkdir(parents=True, exist_ok=True)

    # definition.csv:
    # 1, 2: land in state 10 (AAA), 1 is coastal
    # 3, 4: land in state 20 (BBB), 3 is coastal
    # 5: land in state 30 (CCC, puppet of AAA), 5 is inland
    # 6: land in state 40 (AAA), inland (non-adjacent to 20)
    # 7: lake
    # 8: sea
    (root / "map" / "definition.csv").write_text(
        "\n".join(
            [
                "0;0;0;0;sea;false;unknown;0",
                "1;10;0;0;land;true;plains;1",
                "2;20;0;0;land;false;plains;1",
                "3;30;0;0;land;true;plains;1",
                "4;40;0;0;land;false;plains;1",
                "5;50;0;0;land;false;plains;1",
                "6;60;0;0;land;false;plains;1",
                "7;70;0;0;lake;false;lakes;0",
                "8;80;0;0;sea;false;ocean;0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # States: 10 (AAA), 20 (BBB), 30 (CCC), 40 (AAA)
    (root / "history" / "states" / "10-Alpha.txt").write_text(
        "state={ id=10 history={ owner=AAA add_core_of=AAA } provinces={ 1 2 } }\n",
        encoding="utf-8",
    )
    (root / "history" / "states" / "20-Beta.txt").write_text(
        "state={ id=20 history={ owner=BBB add_core_of=BBB } provinces={ 3 4 } }\n",
        encoding="utf-8",
    )
    (root / "history" / "states" / "30-Gamma.txt").write_text(
        "state={ id=30 history={ owner=CCC add_core_of=CCC } provinces={ 5 } }\n",
        encoding="utf-8",
    )
    (root / "history" / "states" / "40-Delta.txt").write_text(
        "state={ id=40 history={ owner=AAA add_core_of=AAA } provinces={ 6 } }\n",
        encoding="utf-8",
    )

    # AAA puppets CCC at 1936
    (root / "history" / "countries" / "AAA - Alpha.txt").write_text(
        "puppet = CCC\n",
        encoding="utf-8",
    )
    (root / "history" / "countries" / "BBB - Beta.txt").write_text("", encoding="utf-8")
    (root / "history" / "countries" / "CCC - Gamma.txt").write_text("", encoding="utf-8")
    return root


SYNTH_ADJ = {
    1: {2},
    2: {1, 3},
    3: {2, 4},
    4: {3, 5},
    5: {4},
    6: {1},
}


class ProvinceScriptAuditTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.mod = _make_mini_mod(Path(self._tmp.name))

    def tearDown(self):
        self._tmp.cleanup()

    def _run(self, checks=None):
        return psa.run_audit(self.mod, checks=checks, adj_override=SYNTH_ADJ)

    def test_railways_clean_and_broken(self):
        (self.mod / "common/national_focus/test.txt").write_text(
            """
            focus_tree = {
                focus = {
                    id = good_rail
                    completion_reward = {
                        build_railway = {
                            level = 1
                            start_province = 1
                            target_province = 3
                            path = { 1 2 3 }
                        }
                    }
                }
                focus = {
                    id = bad_rail
                    completion_reward = {
                        build_railway = {
                            level = 1
                            start_province = 8
                            path = { 1 7 4 }
                        }
                    }
                }
            }
            """,
            encoding="utf-8",
        )
        issues, counts = self._run(["railways"])
        codes = {i.code for i in issues}
        self.assertIn("RAIL_NON_LAND_ENDPOINT", codes)
        self.assertIn("RAIL_NON_LAND_PATH", codes)
        self.assertIn("RAIL_CHAIN_BREAK", codes)
        self.assertGreaterEqual(counts["railways"], 3)

    def test_buildings_cross_state_and_coastal(self):
        (self.mod / "common/national_focus/test.txt").write_text(
            """
            focus_tree = {
                focus = {
                    id = bldg_test
                    completion_reward = {
                        10 = {
                            add_building_construction = { type = naval_base level = 1 province = 1 }
                            add_building_construction = { type = naval_base level = 1 province = 2 }
                            add_building_construction = { type = bunker level = 1 province = 3 }
                            add_building_construction = { type = dam level = 1 province = 7 }
                        }
                    }
                }
            }
            """,
            encoding="utf-8",
        )
        issues, _ = self._run(["buildings"])
        codes = {i.code for i in issues}
        self.assertIn("BLDG_NON_COASTAL", codes)
        self.assertIn("BLDG_CROSS_STATE", codes)
        self.assertIn("BLDG_NON_LAND", codes)

    def test_province_modifiers_and_highlight_provinces(self):
        (self.mod / "common/decisions/test.txt").write_text(
            """
            cat = {
                ok_dec = {
                    highlight_states = {
                        highlight_state_targets = { state = 10 }
                        highlight_provinces = { 6 }
                    }
                    complete_effect = {
                        10 = {
                            add_province_modifier = {
                                static_modifiers = { flooded }
                                province = { id = 1 id = 2 }
                            }
                        }
                    }
                }
                bad_dec = {
                    highlight_states = {
                        highlight_state_targets = { state = 10 }
                        highlight_provinces = { 3 }
                    }
                    complete_effect = {
                        10 = {
                            remove_province_modifier = {
                                static_modifiers = { flooded }
                                province = { id = 4 }
                            }
                        }
                    }
                }
            }
            """,
            encoding="utf-8",
        )
        issues, _ = self._run(["province_modifiers"])
        codes = {i.code for i in issues}
        self.assertEqual(codes, {"HIGHLIGHT_CROSS_STATE", "PMOD_CROSS_STATE"})
        self.assertEqual(len(issues), 2)

    def test_border_wars_adjacency(self):
        (self.mod / "common/decisions/bw.txt").write_text(
            """
            cat = {
                ok_bw = {
                    complete_effect = {
                        start_border_war = {
                            attacker = { state = 10 }
                            defender = { state = 20 }
                        }
                    }
                }
                bad_bw = {
                    complete_effect = {
                        start_border_war = {
                            attacker = { state = 40 }
                            defender = { state = 20 }
                        }
                    }
                }
            }
            """,
            encoding="utf-8",
        )
        issues, counts = self._run(["border_wars"])
        self.assertEqual(counts["border_wars"], 1)
        self.assertEqual(issues[0].code, "BORDER_WAR_NON_ADJACENT")

    def test_raids_state_province_match(self):
        (self.mod / "common/raids/test.txt").write_text(
            """
            types = {
                ok_raid = {
                    visible = { 10 = { is_owned_by = AAA } }
                    target_loc = { province = 2 }
                }
                bad_raid = {
                    visible = { 10 = { is_owned_by = AAA } }
                    target_loc = { province = 4 }
                }
            }
            """,
            encoding="utf-8",
        )
        issues, counts = self._run(["raids"])
        self.assertEqual(counts["raids"], 1)
        self.assertEqual(issues[0].code, "RAID_STATE_PROV_MISMATCH")

    def test_renaming_state_pinned_cross_state(self):
        (self.mod / "common/on_actions/ren.txt").write_text(
            """
            on_actions = {
                on_state_control_changed = {
                    effect = {
                        if = {
                            limit = { FROM.FROM = { state = 10 } }
                            set_province_name = { id = 1 name = ok_name }
                            reset_province_name = 3
                        }
                    }
                }
            }
            """,
            encoding="utf-8",
        )
        issues, counts = self._run(["renaming"])
        self.assertEqual(counts["renaming"], 1)
        self.assertEqual(issues[0].code, "RENAME_CROSS_STATE")

    def test_oob_puppet_ok_foreign_and_sea_flagged(self):
        (self.mod / "history/units/AAA_1936.txt").write_text(
            """
            units = {
                division = { location = 1 }
                division = { location = 5 }
                division = { location = 3 }
                division = { location = 8 }
                fleet = { naval_base = 1 }
                fleet = { naval_base = 2 }
                fleet = { naval_base = 8 }
            }
            """,
            encoding="utf-8",
        )
        issues, _ = self._run(["oob"])
        codes = sorted(i.code for i in issues)
        self.assertEqual(
            codes,
            [
                "OOB_DIV_FOREIGN_LOC",
                "OOB_DIV_NON_LAND",
                "OOB_FLEET_BAD_BASE",
                "OOB_FLEET_BAD_BASE",
            ],
        )

    def test_boolean_filter_trap_caught(self):
        (self.mod / "common/decisions/formable.txt").write_text(
            """
            cat = {
                bad_dec = {
                    complete_effect = {
                        every_state = {
                            limit = {
                                OR = {
                                    is_core_of = AAA
                                    NOT = { is_core_of = CCC }
                                }
                            }
                            add_core_of = ROOT
                        }
                    }
                }
                good_dec = {
                    complete_effect = {
                        every_state = {
                            limit = {
                                OR = { is_core_of = AAA is_core_of = BBB }
                                NOT = { is_core_of = CCC }
                            }
                            add_core_of = ROOT
                        }
                    }
                }
            }
            """,
            encoding="utf-8",
        )
        issues, counts = self._run(["boolean_filters"])
        self.assertEqual(counts["boolean_filters"], 1)
        self.assertEqual(issues[0].code, "OR_WITH_NOT_STATE_FILTER")


if __name__ == "__main__":
    unittest.main()
