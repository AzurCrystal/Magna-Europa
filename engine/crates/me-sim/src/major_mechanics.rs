//! Temporary Special Projects Breakthrough Bridge (replaced natively by `common/special_projects/` in M4.5).
//!
//! ALL Major-Power mechanics (MEFO Bills, Economy of Conquest, Inner Circle, Italy BoP, Soviet Paranoia,
//! USA Great Depression / Congress, Lend-Lease, and all 63 active nations) are now 100% natively executed
//! by `me_script::ScriptWorld` from real HOI4 v1.20.1 + `mods/Magna-Europa/` scripts!

pub const NUM_SPECIAL_PROJECTS: usize = 6;

/// Per-country 10-year Special Projects breakthrough tracker (`6` projects: Radar/Jet/Armor/Snorkel/Rocket/Atomic).
#[derive(Debug, Clone, Default)]
pub struct SpecialProjectsState {
    pub active_project: Option<u8>,
    pub progress_days: f32,
    /// Bitmask of completed special projects (`0..6`).
    pub completed_mask: u8,
    pub breakthrough_pts: f32,
}

impl SpecialProjectsState {
    pub const PROJECT_COST_DAYS: [f32; NUM_SPECIAL_PROJECTS] = [180.0, 240.0, 160.0, 200.0, 220.0, 320.0];
    pub const PROJECT_MIN_YEAR: [f32; NUM_SPECIAL_PROJECTS] = [1939.5, 1942.5, 1940.5, 1941.5, 1942.0, 1943.5];

    pub fn try_start(&mut self, project_id: u8, cur_year: f32) -> bool {
        let p = project_id as usize;
        if p >= NUM_SPECIAL_PROJECTS || self.active_project.is_some() {
            return false;
        }
        if (self.completed_mask & (1 << p)) != 0 || cur_year < Self::PROJECT_MIN_YEAR[p] {
            return false;
        }
        if self.breakthrough_pts < 1.0 {
            return false;
        }
        self.breakthrough_pts -= 1.0;
        self.active_project = Some(project_id);
        self.progress_days = 0.0;
        true
    }

    pub fn tick_daily(&mut self, research_speed: f32, cur_year: f32, auto_ai: bool) {
        self.breakthrough_pts = (self.breakthrough_pts + 0.0055 * (1.0 + research_speed.max(-0.5))).min(5.0);
        if let Some(pid) = self.active_project {
            self.progress_days += 1.0 + research_speed.max(0.0) * 0.5;
            if self.progress_days >= Self::PROJECT_COST_DAYS[pid as usize] {
                self.completed_mask |= 1 << pid;
                self.active_project = None;
                self.progress_days = 0.0;
            }
        } else if auto_ai && self.breakthrough_pts >= 1.0 {
            for pid in 0..NUM_SPECIAL_PROJECTS as u8 {
                if self.try_start(pid, cur_year) {
                    break;
                }
            }
        }
    }

    #[inline]
    pub fn has(&self, pid: u8) -> bool {
        (self.completed_mask & (1 << pid)) != 0
    }

    #[inline]
    pub fn completed_count(&self) -> u8 {
        self.completed_mask.count_ones() as u8
    }

    /// Derived `(radar_bonus, land_combat_mult, air_combat_mult, naval_sub_mult)` from completed Special Projects.
    #[inline]
    pub fn derived_bonus_mults(&self) -> (f32, f32, f32, f32) {
        let radar = if self.has(0) { 0.15 } else { 0.0 };
        let land = 1.0 + if self.has(2) { 0.10 } else { 0.0 } + if self.has(5) { 0.12 } else { 0.0 };
        let air = 1.0 + if self.has(1) { 0.22 } else { 0.0 } + if self.has(4) { 0.08 } else { 0.0 };
        let sub = 1.0 + if self.has(3) { 0.25 } else { 0.0 };
        (radar, land, air, sub)
    }

    pub fn mix_lockstep_hash(&self, mut h: u64) -> u64 {
        const PRIME: u64 = 0x00000100000001B3;
        h ^= (self.completed_mask as u64) | ((self.active_project.unwrap_or(255) as u64) << 8);
        h = h.wrapping_mul(PRIME);
        h
    }
}
