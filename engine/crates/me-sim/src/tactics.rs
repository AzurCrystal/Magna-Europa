use me_core::*;
use rand::rngs::SmallRng;
use rand::Rng;

#[derive(Debug, Clone, Copy)]
pub struct TacticDef {
    pub id: u8,
    pub name: &'static str,
    pub is_attacker: bool,
    pub attacker_mod: f32,
    pub defender_mod: f32,
    pub width_mod: f32,
    pub countered_by: Option<u8>,
    pub needs_armor: bool,
    pub needs_urban: bool,
}

// Standard-phase tactics compiled from HOI4 v1.20.1 `common/combat_tactics.txt`
pub const TACTIC_BASIC_ATTACK: u8 = 0;
pub const TACTIC_ASSAULT: u8 = 1;
pub const TACTIC_ENCIRCLEMENT: u8 = 2;
pub const TACTIC_SHOCK: u8 = 3;
pub const TACTIC_BREAKTHROUGH: u8 = 4;
pub const TACTIC_BLITZ: u8 = 5;
pub const TACTIC_PLANNED_ATTACK: u8 = 6;

pub const TACTIC_BASIC_DEFEND: u8 = 7;
pub const TACTIC_COUNTERATTACK: u8 = 8;
pub const TACTIC_AMBUSH: u8 = 9;
pub const TACTIC_DELAY: u8 = 10;
pub const TACTIC_TACTICAL_WITHDRAWAL: u8 = 11;
pub const TACTIC_ELASTIC_DEFENSE: u8 = 12;
pub const TACTIC_BACKHAND_BLOW: u8 = 13;
pub const TACTIC_URBAN_DEFENSE: u8 = 14;

pub const TACTICS: [TacticDef; 15] = [
    // Attackers (0..=6)
    TacticDef { id: 0, name: "Attack", is_attacker: true, attacker_mod: 0.05, defender_mod: 0.0, width_mod: 0.0, countered_by: Some(TACTIC_COUNTERATTACK), needs_armor: false, needs_urban: false },
    TacticDef { id: 1, name: "Assault", is_attacker: true, attacker_mod: 0.25, defender_mod: 0.0, width_mod: 0.0, countered_by: Some(TACTIC_COUNTERATTACK), needs_armor: false, needs_urban: false },
    TacticDef { id: 2, name: "Encirclement", is_attacker: true, attacker_mod: 0.25, defender_mod: 0.05, width_mod: 0.50, countered_by: Some(TACTIC_TACTICAL_WITHDRAWAL), needs_armor: false, needs_urban: false },
    TacticDef { id: 3, name: "Shock", is_attacker: true, attacker_mod: 0.0, defender_mod: -0.25, width_mod: 0.0, countered_by: Some(TACTIC_AMBUSH), needs_armor: false, needs_urban: false },
    TacticDef { id: 4, name: "Breakthrough", is_attacker: true, attacker_mod: 0.25, defender_mod: -0.15, width_mod: 0.0, countered_by: Some(TACTIC_BACKHAND_BLOW), needs_armor: true, needs_urban: false },
    TacticDef { id: 5, name: "Blitz", is_attacker: true, attacker_mod: 0.15, defender_mod: -0.15, width_mod: 0.0, countered_by: Some(TACTIC_ELASTIC_DEFENSE), needs_armor: true, needs_urban: false },
    TacticDef { id: 6, name: "Planned Attack", is_attacker: true, attacker_mod: 0.15, defender_mod: 0.0, width_mod: 0.0, countered_by: None, needs_armor: false, needs_urban: false },
    // Defenders (7..=14)
    TacticDef { id: 7, name: "Defend", is_attacker: false, attacker_mod: 0.0, defender_mod: 0.05, width_mod: 0.0, countered_by: None, needs_armor: false, needs_urban: false },
    TacticDef { id: 8, name: "Counterattack", is_attacker: false, attacker_mod: 0.0, defender_mod: 0.25, width_mod: 0.0, countered_by: None, needs_armor: false, needs_urban: false },
    TacticDef { id: 9, name: "Ambush", is_attacker: false, attacker_mod: -0.25, defender_mod: 0.0, width_mod: 0.0, countered_by: Some(TACTIC_BREAKTHROUGH), needs_armor: false, needs_urban: false },
    TacticDef { id: 10, name: "Delay", is_attacker: false, attacker_mod: -0.25, defender_mod: -0.15, width_mod: 0.0, countered_by: Some(TACTIC_SHOCK), needs_armor: false, needs_urban: false },
    TacticDef { id: 11, name: "Tactical Withdrawal", is_attacker: false, attacker_mod: -0.25, defender_mod: -0.05, width_mod: -0.25, countered_by: None, needs_armor: false, needs_urban: false },
    TacticDef { id: 12, name: "Elastic Defense", is_attacker: false, attacker_mod: -0.15, defender_mod: 0.10, width_mod: 0.0, countered_by: None, needs_armor: false, needs_urban: false },
    TacticDef { id: 13, name: "Backhand Blow", is_attacker: false, attacker_mod: -0.20, defender_mod: 0.25, width_mod: 0.0, countered_by: None, needs_armor: false, needs_urban: false },
    TacticDef { id: 14, name: "Urban Defense", is_attacker: false, attacker_mod: -0.05, defender_mod: 0.05, width_mod: 0.0, countered_by: None, needs_armor: false, needs_urban: true },
];

/// Pick 12-hour attacker & defender tactics using HOI4's recon/initiative counter advantage
/// (`RECON_SKILL_IMPACT = 5`, `INITIATIVE_PICK_COUNTER_ADVANTAGE_FACTOR = 0.35`).
pub fn roll_combat_tactics(
    att_has_armor: bool,
    att_recon: f32,
    def_recon: f32,
    terrain: TerrainType,
    rng: &mut SmallRng,
) -> (u8, u8) {
    let att_pool: [u8; 7] = [
        TACTIC_BASIC_ATTACK,
        TACTIC_ASSAULT,
        TACTIC_ENCIRCLEMENT,
        TACTIC_SHOCK,
        TACTIC_BREAKTHROUGH,
        TACTIC_BLITZ,
        TACTIC_PLANNED_ATTACK,
    ];
    let def_pool: [u8; 8] = [
        TACTIC_BASIC_DEFEND,
        TACTIC_COUNTERATTACK,
        TACTIC_AMBUSH,
        TACTIC_DELAY,
        TACTIC_TACTICAL_WITHDRAWAL,
        TACTIC_ELASTIC_DEFENSE,
        TACTIC_BACKHAND_BLOW,
        TACTIC_URBAN_DEFENSE,
    ];

    let pick_att = |rng: &mut SmallRng, preferred_counter: Option<u8>| -> u8 {
        let mut weights = [0.0f32; 7];
        let mut sum = 0.0f32;
        for (i, &tid) in att_pool.iter().enumerate() {
            let td = TACTICS[tid as usize];
            if td.needs_armor && !att_has_armor {
                continue;
            }
            let mut w = if tid == TACTIC_BASIC_ATTACK { 4.0 } else { 2.0 };
            if att_has_armor && td.needs_armor {
                w *= 2.0;
            }
            if preferred_counter == Some(tid) {
                w *= 3.5; // Initiative counter-pick bonus
            }
            weights[i] = w;
            sum += w;
        }
        let mut r = rng.gen::<f32>() * sum.max(1e-4);
        for (i, &w) in weights.iter().enumerate() {
            r -= w;
            if r <= 0.0 {
                return att_pool[i];
            }
        }
        TACTIC_BASIC_ATTACK
    };

    let pick_def = |rng: &mut SmallRng, preferred_counter: Option<u8>| -> u8 {
        let mut weights = [0.0f32; 8];
        let mut sum = 0.0f32;
        for (i, &tid) in def_pool.iter().enumerate() {
            let td = TACTICS[tid as usize];
            if td.needs_urban && terrain != TerrainType::Urban {
                continue;
            }
            let mut w = if tid == TACTIC_BASIC_DEFEND { 4.0 } else { 2.0 };
            if preferred_counter == Some(tid) {
                w *= 3.5;
            }
            weights[i] = w;
            sum += w;
        }
        let mut r = rng.gen::<f32>() * sum.max(1e-4);
        for (i, &w) in weights.iter().enumerate() {
            r -= w;
            if r <= 0.0 {
                return def_pool[i];
            }
        }
        TACTIC_BASIC_DEFEND
    };

    // Side with better recon picks second with counter-chance (`INITIATIVE_PICK_COUNTER_ADVANTAGE_FACTOR = 0.35`)
    if att_recon >= def_recon {
        let def_t = pick_def(rng, None);
        let ctr = if rng.gen::<f32>() < 0.35 {
            TACTICS[def_t as usize].countered_by
        } else {
            None
        };
        let att_t = pick_att(rng, ctr);
        (att_t, def_t)
    } else {
        let att_t = pick_att(rng, None);
        let ctr = if rng.gen::<f32>() < 0.35 {
            TACTICS[att_t as usize].countered_by
        } else {
            None
        };
        let def_t = pick_def(rng, ctr);
        (att_t, def_t)
    }
}

/// Effective (attacker_mod, defender_mod, width_mod) accounting for tactic countering.
pub fn effective_tactic_mods(att_id: u8, def_id: u8) -> (f32, f32, f32) {
    let a = TACTICS[att_id.min(14) as usize];
    let d = TACTICS[def_id.min(14) as usize];
    let att_countered = a.countered_by == Some(def_id);
    let def_countered = d.countered_by == Some(att_id);

    let mut att_m = 0.0f32;
    let mut def_m = 0.0f32;
    let mut wid_m = 0.0f32;
    if !att_countered {
        att_m += a.attacker_mod;
        def_m += a.defender_mod;
        wid_m += a.width_mod;
    }
    if !def_countered {
        att_m += d.attacker_mod;
        def_m += d.defender_mod;
        wid_m += d.width_mod;
    }
    (att_m, def_m, wid_m)
}
