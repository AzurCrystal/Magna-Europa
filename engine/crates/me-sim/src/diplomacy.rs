//! Native Clausewitz Diplomacy, Capitulation, Minimum Viable Peace Conference, & Volunteers Bridge.
//!
//! ALL wars, factions, guarantees, non-aggression pacts, puppets/autonomy, lend-lease, alliances,
//! and historical diplomatic chains (Anschluss, Munich, Molotov-Ribbentrop, Danzig, Weserubung,
//! Around Maginot, Barbarossa, Winter War, Vichy, German Civil War, etc.) are 100% executed by
//! `me_script::ScriptWorld` from real HOI4 v1.20.1 + `mods/Magna-Europa/` scripts!
//!
//! This module handles the PHYSICAL map consequences that Clausewitz scripts expect the C++ engine to perform:
//! 1. Daily live VP-based `surrender_progress` calculation + `collaborations` + `effective_surrender_limit`
//! 2. Capitulation execution (`c.capitulated = true`, firing `on_capitulation`, transferring remaining states to primary enemy occupier, eliminating pocketed divisions)
//! 3. Minimum Viable Peace Conference when all non-capitulated majors (or all countries if no major) on one side of a war capitulate (`on_peaceconference_ended`)
//! 4. Volunteers sending (respecting `EDO_defines.lua` 2× scale: `VOLUNTEERS_PER_COUNTRY = 0.10`, `MAX_VOLUNTEER_ARMY_FRACTION = 0.50`)

use crate::SimState;
use me_core::*;
use me_script::ir::TagId;
use me_script::vm;
use me_script::world::ScriptWorld;
use std::collections::BTreeMap;

/// Exact `EDO_defines.lua` 2× volunteer scale constants.
pub const ME_VOLUNTEERS_DIVISIONS_REQUIRED: u16 = 30;
pub const ME_VOLUNTEERS_PER_TARGET_PROVINCE: f32 = 0.10;
pub const ME_MAX_VOLUNTEER_ARMY_FRACTION: f32 = 0.50;

/// Compute whether two tags are currently at war (O(active_wars), typically 0..5).
#[inline]
pub fn are_at_war(script: &ScriptWorld, a: TagId, b: TagId) -> bool {
    script.are_at_war(a, b)
}

/// Compute whether two tags are allied (same tag, same faction, overlord/subject, or fighting on same side of a war).
#[inline]
pub fn are_allied(script: &ScriptWorld, a: TagId, b: TagId) -> bool {
    script.are_allied(a, b)
}

/// True if `tag` is currently involved in any active war.
#[inline]
pub fn is_tag_at_war(script: &ScriptWorld, tag: TagId) -> bool {
    script.is_at_war(tag)
}

/// Update daily `surrender_progress`, trigger real `on_capitulation` & state transfer when a warring
/// country exceeds `effective_surrender_limit`, and resolve finished wars via Minimum Viable Peace Conference!
pub fn tick_daily_capitulation_and_peace(state: &mut SimState) {
    if state.script.wars.iter().all(|w| !w.active) {
        return;
    }

    let nt = state.script.countries.len();
    let mut owned_vp = vec![0.0f32; nt];
    let mut held_vp = vec![0.0f32; nt];
    // Track which enemy holds the most owned VPs of each country (primary occupier on capitulation!)
    let mut occupier_vp: BTreeMap<(TagId, TagId), f32> = BTreeMap::new();

    for p in &state.scenario.provinces {
        let si = p.state_local_id as usize;
        if si >= state.script.states.len() {
            continue;
        }
        let owner = state.script.states[si].owner;
        if owner == TAG_NONE || (owner as usize) >= nt {
            continue;
        }
        // Exact HOI4 capitulation rule: surrender progress counts ONLY CORE states of `owner`
        // (non-core African/Levantine colonies never stop France, Belgium, or Netherlands from capitulating!)
        if !state.script.states[si].cores.contains(&owner) {
            continue;
        }
        let vp = (p.vp as f32).max(0.0);
        if vp <= 0.0 {
            continue;
        }
        owned_vp[owner as usize] += vp;
        let ctrl = state.controllers[p.local_id as usize];
        if ctrl == owner || state.script.are_allied(owner, ctrl) {
            held_vp[owner as usize] += vp;
        } else if ctrl != TAG_NONE && state.script.are_at_war(owner, ctrl) {
            *occupier_vp.entry((owner, ctrl)).or_insert(0.0) += vp;
        }
    }

    // Also count province count fallback for 0-VP microstates
    let mut owned_provs = vec![0u32; nt];
    let mut held_provs = vec![0u32; nt];
    for p in &state.scenario.provinces {
        let si = p.state_local_id as usize;
        if si >= state.script.states.len() {
            continue;
        }
        let owner = state.script.states[si].owner;
        if owner == TAG_NONE || (owner as usize) >= nt {
            continue;
        }
        owned_provs[owner as usize] += 1;
        let ctrl = state.controllers[p.local_id as usize];
        if ctrl == owner || state.script.are_allied(owner, ctrl) {
            held_provs[owner as usize] += 1;
        }
    }

    let mut newly_capitulated: Vec<(TagId, TagId)> = Vec::new(); // (loser, primary_occupier)
    let mut newly_uncapitulated: Vec<(TagId, bool)> = Vec::new(); // (tag, was_exile)
    let active_snapshot = state.script.active_tags.clone();

    for &tid in &active_snapshot {
        let idx = tid as usize;
        let c = &state.script.countries[idx];
        if c.exists && c.capitulated {
            let cap_held = c.capital_state.map_or(false, |csi| {
                state.state_rep_prov.get(csi as usize).map_or(false, |&rp| {
                    let ctrl = state.controllers[rp as usize];
                    ctrl == tid || state.script.are_allied(tid, ctrl)
                })
            });
            // Exact HOI4 `00_defines.lua` (`UNCAPITULATE_LEVEL = 0.1`) uncapitulation rule:
            // war ended, OR controls capital AND recovered >= 10% of core VPs!
            // (Exiled tags like Free France hold 0% of core VPs overseas and therefore stay capitulated.)
            const UNCAPITULATE_LEVEL: f32 = 0.10;
            let vp_recov = owned_vp[idx] > 0.5 && (held_vp[idx] / owned_vp[idx]) >= UNCAPITULATE_LEVEL;
            if !state.script.is_at_war(tid) || (cap_held && vp_recov) {
                newly_uncapitulated.push((tid, c.in_exile));
            }
            continue;
        }
        if !c.exists || !state.script.is_at_war(tid) {
            if !state.script.is_at_war(tid) {
                state.script.countries[idx].surrender_progress = 0.0;
            }
            continue;
        }

        let prog = if owned_vp[idx] > 0.5 {
            (1.0 - held_vp[idx] / owned_vp[idx]).clamp(0.0, 1.0)
        } else if owned_provs[idx] > 0 {
            (1.0 - held_provs[idx] as f32 / owned_provs[idx] as f32).clamp(0.0, 1.0)
        } else {
            1.0
        };
        state.script.countries[idx].surrender_progress = prog;

        // Pick primary enemy occupier by VP captured (fallback: first active war enemy!)
        let mut best_occ: Option<(f32, TagId)> = None;
        for (&(ow, occ), &v) in &occupier_vp {
            if ow == tid && best_occ.map_or(true, |(bv, _)| v > bv) {
                best_occ = Some((v, occ));
            }
        }
        let primary_occ = best_occ
            .map(|(_, t)| {
                // Authentic HOI4 warscore / faction-leader capitulation rule: when a faction ally (e.g. ITA)
                // fights alongside an actively invading major faction leader (e.g. GER in France), credit
                // the capitulation (`victor` / `FROM` in `on_capitulation`) to the faction leader!
                if let Some(fl) = state.script.faction_leader_of(t) {
                    if fl != t
                        && state.script.are_at_war(fl, tid)
                        && state.script.countries.get(fl as usize).map_or(false, |c| c.exists && !c.capitulated && c.is_major)
                    {
                        return fl;
                    }
                }
                t
            })
            .unwrap_or_else(|| {
            for w in &state.script.wars {
                if !w.active { continue; }
                if w.attackers.contains(&tid) {
                    if let Some(&d) = w.defenders.first() { return d; }
                } else if w.defenders.contains(&tid) {
                    if let Some(&a) = w.attackers.first() { return a; }
                }
            }
            TAG_NONE
        });

        let collab = if primary_occ != TAG_NONE && (primary_occ as usize) < nt {
            state.script.countries[primary_occ as usize]
                .collaborations
                .get(&tid)
                .copied()
                .unwrap_or(0.0)
        } else {
            0.0
        };
        let eff_limit = state.script.countries[idx].effective_surrender_limit(collab);
        if prog >= eff_limit && primary_occ != TAG_NONE {
            newly_capitulated.push((tid, primary_occ));
        }
    }

    // Execute Uncapitulations / Exile Reinstatements when a capitulated tag recovers its capital or >=50% core VPs!
    for (tag, was_exile) in newly_uncapitulated {
        let host = state.script.faction_leader_of(tag).unwrap_or(tag);
        state.script.countries[tag as usize].capitulated = false;
        state.script.countries[tag as usize].in_exile = false;
        state.script.countries[tag as usize].surrender_progress = 0.0;
        vm::fire_on_action(&state.script_db, &mut state.script, "on_uncapitulation", tag, host);
        if was_exile {
            vm::fire_on_action(&state.script_db, &mut state.script, "on_exile_government_reinstated", tag, host);
        }
        state.drain_script_bridge_ops();
    }

    // Execute Capitulations (setting flag, firing real `on_capitulation` scripts like Vichy France, transferring remaining states!)
    for (loser, victor) in newly_capitulated {
        state.script.countries[loser as usize].capitulated = true;
        state.script.countries[loser as usize].surrender_progress = 1.0;
        // Authentic HOI4 Government-in-Exile initial legitimacy upon capitulation (`25.0`, growing via daily exile tick!)
        state.script.countries[loser as usize].legitimacy = 25.0;

        // Exact HOI4 engine capitulation order:
        // 1) `on_capitulation_immediate` fires BEFORE remaining territory transfers
        vm::fire_on_action(&state.script_db, &mut state.script, "on_capitulation_immediate", loser, victor);
        state.drain_script_bridge_ops();

        // 2) Transfer all remaining controlled provinces still held by `loser` (and any capital/heartland
        //    provinces held by a minor/non-leader faction ally of `victor`) to `victor` so `on_capitulation`
        //    sees `victor` controlling the defeated capital (e.g. `563 = { is_controlled_by = GER }` for Vichy!).
        let cap_si = state.script.countries[loser as usize].capital_state;
        for p in &state.scenario.provinces {
            let pid = p.local_id as usize;
            let si = p.state_local_id as usize;
            let cur_c = state.controllers[pid];
            let st_ow = state.script.states[si].owner;
            if cur_c == loser {
                if st_ow == loser {
                    state.controllers[pid] = victor;
                } else if state.script.are_at_war(loser, st_ow) {
                    state.controllers[pid] = st_ow;
                }
            } else if st_ow == loser
                && cur_c != victor
                && Some(si as u16) == cap_si
                && state.script.in_same_faction(cur_c, victor)
            {
                state.controllers[pid] = victor;
            }
        }
        let mut ctrl_changes: Vec<(usize, TagId, TagId)> = Vec::new();
        for (si, &rep) in state.state_rep_prov.iter().enumerate() {
            if si < state.script.states.len() && (rep as usize) < state.controllers.len() {
                let oc = state.script.states[si].controller;
                let nc = state.controllers[rep as usize];
                if oc != nc {
                    state.script.states[si].controller = nc;
                    if oc != TAG_NONE && nc != TAG_NONE {
                        ctrl_changes.push((si, oc, nc));
                    }
                }
            }
        }
        for (si, oc, nc) in ctrl_changes {
            vm::fire_on_action_state(
                &state.script_db,
                &mut state.script,
                "on_state_control_changed",
                nc,
                oc,
                si as me_script::ir::StateIdx,
            );
        }
        // 3) Fire real HOI4 `on_capitulation` (ROOT = loser, FROM = victor) AFTER territory transfer so Vichy / exile events fire natively!
        vm::fire_on_action(&state.script_db, &mut state.script, "on_capitulation", loser, victor);
        // 4) If `loser` still belongs to a faction with a living non-capitulated leader, establish Government-in-Exile & fire `on_government_exiled`!
        if let Some(host) = state.script.faction_leader_of(loser) {
            if host != loser && state.script.countries.get(host as usize).map_or(false, |hc| hc.exists && !hc.capitulated) {
                state.script.countries[loser as usize].in_exile = true;
                vm::fire_on_action(&state.script_db, &mut state.script, "on_government_exiled", loser, host);
            }
        }
        state.drain_script_bridge_ops();
        // Disband units of `loser` still trapped on enemy/lost soil (exiled units on allied soil survive!)
        for u in &mut state.units {
            if u.alive && u.country == loser {
                let c_here = state.controllers[u.prov as usize];
                if !state.script.are_allied(loser, c_here) {
                    u.alive = false;
                }
            }
        }
        state.supply_dirty = true;
        state.invalidate_all_bot_caches();
    }

    // Minimum Viable Peace Conference: resolve any active war where ALL majors (or all tags if no majors) on one side capitulated!
    let mut resolved_wars: Vec<(usize, bool)> = Vec::new(); // (war_idx, attackers_won)
    for (wi, w) in state.script.wars.iter().enumerate() {
        if !w.active {
            continue;
        }
        let side_defeated = |side: &[TagId]| -> bool {
            let active_tags: Vec<TagId> = side
                .iter()
                .copied()
                .filter(|&t| (t as usize) < nt && state.script.countries[t as usize].exists)
                .collect();
            if active_tags.is_empty() {
                return true;
            }
            let has_major = active_tags.iter().any(|&t| state.script.countries[t as usize].is_major);
            if has_major {
                active_tags
                    .iter()
                    .filter(|&&t| state.script.countries[t as usize].is_major)
                    .all(|&t| state.script.countries[t as usize].capitulated)
            } else {
                active_tags.iter().all(|&t| state.script.countries[t as usize].capitulated)
            }
        };
        let def_lost = side_defeated(&w.defenders);
        let att_lost = side_defeated(&w.attackers);
        if def_lost {
            resolved_wars.push((wi, true));
        } else if att_lost {
            resolved_wars.push((wi, false));
        }
    }

    for (wi, att_won) in resolved_wars {
        let (winners, losers) = {
            let w = &state.script.wars[wi];
            if att_won {
                (w.attackers.clone(), w.defenders.clone())
            } else {
                (w.defenders.clone(), w.attackers.clone())
            }
        };
        let lead_victor = winners
            .iter()
            .copied()
            .find(|&t| (t as usize) < nt && state.script.countries[t as usize].exists && !state.script.countries[t as usize].capitulated)
            .or_else(|| winners.first().copied())
            .unwrap_or(TAG_NONE);

        let is_cw_war = state.script.wars[wi].is_civil_war;
        if let Some(&first_l) = losers.first() {
            if lead_victor != TAG_NONE {
                vm::fire_on_action(&state.script_db, &mut state.script, "on_peaceconference_started", lead_victor, first_l);
                if is_cw_war {
                    vm::fire_on_action(&state.script_db, &mut state.script, "on_civil_war_end_before_annexation", lead_victor, first_l);
                }
            }
        }

        if lead_victor != TAG_NONE {
            // Award each loser state to: (1) winner with core/claim, else (2) winner currently controlling it, else (3) lead_victor!
            let mut peace_ctrl_changes: Vec<(usize, TagId, TagId)> = Vec::new();
            for si in 0..state.script.states.len() {
                let ow = state.script.states[si].owner;
                if !losers.contains(&ow) {
                    continue;
                }
                let ctrl = state.script.states[si].controller;
                let recipient = winners
                    .iter()
                    .copied()
                    .find(|&wt| state.script.states[si].cores.contains(&wt) || state.script.states[si].claims.contains(&wt))
                    .or_else(|| if winners.contains(&ctrl) { Some(ctrl) } else { None })
                    .unwrap_or(lead_victor);
                state.script.states[si].owner = recipient;
                if ctrl != recipient {
                    state.script.states[si].controller = recipient;
                    if ctrl != ow && ctrl != TAG_NONE && recipient != TAG_NONE {
                        peace_ctrl_changes.push((si, ctrl, recipient));
                    }
                }
                for &pid in &state.state_provs[si] {
                    state.controllers[pid as usize] = recipient;
                }
            }
            for (si, oc, nc) in peace_ctrl_changes {
                vm::fire_on_action_state(
                    &state.script_db,
                    &mut state.script,
                    "on_state_control_changed",
                    nc,
                    oc,
                    si as me_script::ir::StateIdx,
                );
            }
            for &lt in &losers {
                if (lt as usize) < nt {
                    let still_owns = state.script.states.iter().any(|s| s.owner == lt);
                    if !still_owns {
                        state.script.countries[lt as usize].exists = false;
                        state.script.countries[lt as usize].capitulated = false;
                        for u in &mut state.units {
                            if u.alive && u.country == lt {
                                u.alive = false;
                            }
                        }
                    }
                }
            }
        }

        state.script.wars[wi].active = false;
        // Fire `on_peaceconference_ended` (and `on_civil_war_end` for civil wars)
        if let Some(&first_l) = losers.first() {
            if lead_victor != TAG_NONE {
                if is_cw_war {
                    vm::fire_on_action(&state.script_db, &mut state.script, "on_civil_war_end", lead_victor, first_l);
                }
                vm::fire_on_action(&state.script_db, &mut state.script, "on_peaceconference_ended", lead_victor, first_l);
            }
        }
        state.script.refresh_active_tags();
        state.script.recompute_state_caches();
        state.supply_dirty = true;
        state.invalidate_all_bot_caches();
    }
}

/// Send volunteer divisions from `sender` to `recipient` (honoring `EDO_defines.lua` 2× volunteer scale!).
pub fn try_send_volunteers(state: &mut SimState, sender: TagId, recipient: TagId) -> u16 {
    if sender == recipient || sender == TAG_NONE || recipient == TAG_NONE {
        return 0;
    }
    if state.script.is_at_war(sender) || !state.script.is_at_war(recipient) || state.script.are_at_war(sender, recipient) {
        return 0;
    }
    let sender_divs: Vec<usize> = state
        .units
        .iter()
        .enumerate()
        .filter(|(_, u)| u.alive && u.country == sender && !u.retreating)
        .map(|(i, _)| i)
        .collect();
    if (sender_divs.len() as u16) < ME_VOLUNTEERS_DIVISIONS_REQUIRED {
        return 0;
    }
    let rec_provs = state
        .controllers
        .iter()
        .filter(|&&c| c == recipient)
        .count() as f32;
    let bonus_size = state
        .script
        .countries
        .get(sender as usize)
        .map_or(0.0, |c| c.modifiers.send_volunteer_size);
    let max_vol = ((rec_provs * ME_VOLUNTEERS_PER_TARGET_PROVINCE).floor() + bonus_size)
        .min((sender_divs.len() as f32 * ME_MAX_VOLUNTEER_ARMY_FRACTION).floor())
        .clamp(2.0, 12.0) as u16;
    let already = state.script.countries[sender as usize]
        .volunteers_sent
        .get(&recipient)
        .copied()
        .unwrap_or(0);
    if already >= max_vol {
        return 0;
    }
    let rec_cap = state.live_capital_prov(recipient);
    if rec_cap == u16::MAX {
        return 0;
    }
    let to_send = (max_vol - already) as usize;
    let mut sent = 0u16;
    for uid in sender_divs.into_iter().take(to_send) {
        state.units[uid].prov = rec_cap;
        state.units[uid].target_prov = None;
        state.units[uid].move_progress = 0.0;
        sent += 1;
    }
    if sent > 0 {
        *state.script.countries[sender as usize]
            .volunteers_sent
            .entry(recipient)
            .or_insert(0) += sent;
        vm::fire_on_action(&state.script_db, &mut state.script, "on_send_volunteers", sender, recipient);
    }
    sent
}

/// Detonate a nuclear bomb on `target_state`, applying authentic war-support/infrastructure damage and firing `on_nuke_drop`!
pub fn drop_nuclear_bomb(state: &mut SimState, attacker: TagId, target_state: usize) -> bool {
    let ai = attacker as usize;
    if ai >= state.script.countries.len() || target_state >= state.script.states.len() {
        return false;
    }
    if state.script.countries[ai].nuclear_bombs == 0 {
        return false;
    }
    let target_ctrl = state.script.states[target_state].controller;
    if target_ctrl == TAG_NONE || !state.script.are_at_war(attacker, target_ctrl) {
        return false;
    }
    state.script.countries[ai].nuclear_bombs -= 1;
    state.script.states[target_state].infra = state.script.states[target_state].infra.saturating_sub(2);
    if (target_ctrl as usize) < state.script.countries.len() {
        let tc = &mut state.script.countries[target_ctrl as usize];
        tc.base_war_support = (tc.base_war_support - 0.10).clamp(0.0, 1.0);
        tc.base_stability = (tc.base_stability - 0.05).clamp(0.0, 1.0);
    }
    vm::fire_on_action_state(
        &state.script_db,
        &mut state.script,
        "on_nuke_drop",
        attacker,
        target_ctrl,
        target_state as me_script::ir::StateIdx,
    );
    state.drain_script_bridge_ops();
    true
}
