//! Exact HOI4 Virtual File System (VFS) loader honoring `descriptor.mod` `replace_path` directives.
//!
//! Resolution rules (1:1 with `hoi4.exe`):
//! 1. Parse every `replace_path = "..."` line in `<mod_dir>/descriptor.mod`.
//! 2. For any logical directory `rel_dir`:
//!    - If `rel_dir` equals or sits inside any `replace_path`: load ONLY from `<mod_dir>/<rel_dir>`.
//!    - Otherwise: load from `<vanilla_dir>/<rel_dir>` first, then override matching filenames (case-insensitive)
//!      with `<mod_dir>/<rel_dir>`.
//! 3. Return entries in deterministic case-insensitive alphabetical order (matching Clausewitz load order).

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FileOrigin {
    Mod,
    Vanilla,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VfsEntry {
    pub file_id: u16,
    pub rel_path: String,
    pub abs_path: PathBuf,
    pub origin: FileOrigin,
}

#[derive(Debug, Clone)]
pub struct Vfs {
    pub mod_dir: PathBuf,
    pub vanilla_dir: PathBuf,
    pub replace_paths: HashSet<String>,
}

impl Vfs {
    pub fn new(mod_dir: impl Into<PathBuf>, vanilla_dir: impl Into<PathBuf>) -> Result<Self> {
        let mod_dir = mod_dir.into();
        let vanilla_dir = vanilla_dir.into();
        let desc_path = mod_dir.join("descriptor.mod");
        let mut replace_paths = HashSet::new();
        if desc_path.exists() {
            let text = read_text_lossy(&desc_path)?;
            for line in text.lines() {
                let l = line.trim();
                if let Some(rest) = l.strip_prefix("replace_path") {
                    let rest = rest.trim_start();
                    if let Some(rest) = rest.strip_prefix('=') {
                        let val = rest.trim().trim_matches('"').replace('\\', "/");
                        let norm = val.trim_matches('/').to_ascii_lowercase();
                        if !norm.is_empty() {
                            replace_paths.insert(norm);
                        }
                    }
                }
            }
        }
        Ok(Self {
            mod_dir,
            vanilla_dir,
            replace_paths,
        })
    }

    /// True if `rel_dir` is covered by a `replace_path` entry in `descriptor.mod`.
    pub fn is_replaced(&self, rel_dir: &str) -> bool {
        let norm = rel_dir.replace('\\', "/").trim_matches('/').to_ascii_lowercase();
        if self.replace_paths.contains(&norm) {
            return true;
        }
        for rp in &self.replace_paths {
            if norm.starts_with(&format!("{}/", rp)) {
                return true;
            }
        }
        false
    }

    /// List all files matching `ext` (e.g. `".txt"`) directly inside `rel_dir` (non-recursive, matching HOI4),
    /// with deterministic alphabetical ordering and exact `replace_path` / Mod-over-Vanilla precedence.
    pub fn list_dir(&self, rel_dir: &str, ext: &str, next_file_id: &mut u16) -> Result<Vec<VfsEntry>> {
        let norm_dir = rel_dir.replace('\\', "/").trim_matches('/').to_string();
        let ext_lower = ext.to_ascii_lowercase();
        let replaced = self.is_replaced(&norm_dir);

        // Keyed by lowercase filename -> (display_name, abs_path, origin)
        let mut merged: BTreeMap<String, (String, PathBuf, FileOrigin)> = BTreeMap::new();

        if !replaced {
            let vdir = self.vanilla_dir.join(&norm_dir);
            if vdir.is_dir() {
                for ent in fs::read_dir(&vdir).with_context(|| format!("reading {}", vdir.display()))? {
                    let ent = ent?;
                    let path = ent.path();
                    if path.is_file() {
                        if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                            let lname = name.to_ascii_lowercase();
                            if lname.ends_with(&ext_lower) {
                                merged.insert(lname, (name.to_string(), path, FileOrigin::Vanilla));
                            }
                        }
                    }
                }
            }
        }

        let mdir = self.mod_dir.join(&norm_dir);
        if mdir.is_dir() {
            for ent in fs::read_dir(&mdir).with_context(|| format!("reading {}", mdir.display()))? {
                let ent = ent?;
                let path = ent.path();
                if path.is_file() {
                    if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                        let lname = name.to_ascii_lowercase();
                        if lname.ends_with(&ext_lower) {
                            merged.insert(lname, (name.to_string(), path, FileOrigin::Mod));
                        }
                    }
                }
            }
        }

        let mut out = Vec::with_capacity(merged.len());
        for (_, (name, abs_path, origin)) in merged {
            let fid = *next_file_id;
            *next_file_id = next_file_id.saturating_add(1);
            let rel_path = format!("{}/{}", norm_dir, name);
            out.push(VfsEntry {
                file_id: fid,
                rel_path,
                abs_path,
                origin,
            });
        }
        Ok(out)
    }

    /// List files recursively under `rel_dir` (for directories like `common/doctrines` or `common/special_projects`
    /// that use subdirectories in HOI4 v1.20!).
    pub fn list_dir_recursive(&self, rel_dir: &str, ext: &str, next_file_id: &mut u16) -> Result<Vec<VfsEntry>> {
        let norm_dir = rel_dir.replace('\\', "/").trim_matches('/').to_string();
        let ext_lower = ext.to_ascii_lowercase();
        let replaced = self.is_replaced(&norm_dir);

        let mut merged: BTreeMap<String, (String, PathBuf, FileOrigin)> = BTreeMap::new();

        fn walk(
            base: &Path,
            cur: &Path,
            norm_prefix: &str,
            ext_lower: &str,
            origin: FileOrigin,
            out: &mut BTreeMap<String, (String, PathBuf, FileOrigin)>,
        ) -> Result<()> {
            if !cur.is_dir() {
                return Ok(());
            }
            for ent in fs::read_dir(cur).with_context(|| format!("reading {}", cur.display()))? {
                let ent = ent?;
                let p = ent.path();
                if p.is_dir() {
                    walk(base, &p, norm_prefix, ext_lower, origin, out)?;
                } else if p.is_file() {
                    let rel = p.strip_prefix(base).unwrap_or(&p).to_string_lossy().replace('\\', "/");
                    let rel_l = rel.to_ascii_lowercase();
                    if rel_l.ends_with(ext_lower) {
                        let full_rel = format!("{}/{}", norm_prefix, rel);
                        out.insert(full_rel.to_ascii_lowercase(), (full_rel, p, origin));
                    }
                }
            }
            Ok(())
        }

        if !replaced {
            let vdir = self.vanilla_dir.join(&norm_dir);
            walk(&vdir, &vdir, &norm_dir, &ext_lower, FileOrigin::Vanilla, &mut merged)?;
        }
        let mdir = self.mod_dir.join(&norm_dir);
        walk(&mdir, &mdir, &norm_dir, &ext_lower, FileOrigin::Mod, &mut merged)?;

        let mut out = Vec::with_capacity(merged.len());
        for (_, (rel_path, abs_path, origin)) in merged {
            let fid = *next_file_id;
            *next_file_id = next_file_id.saturating_add(1);
            out.push(VfsEntry {
                file_id: fid,
                rel_path,
                abs_path,
                origin,
            });
        }
        Ok(out)
    }
}

/// Read a Clausewitz `.txt` file safely: strips UTF-8 BOM and falls back cleanly to Windows-1252/Latin-1
/// for legacy non-UTF-8 bytes in comments or localized names.
pub fn read_text_lossy(path: &Path) -> Result<String> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let slice = if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        &bytes[3..]
    } else {
        &bytes[..]
    };
    match std::str::from_utf8(slice) {
        Ok(s) => Ok(s.to_string()),
        Err(_) => {
            // Lossless Latin-1 decode (preserves all ASCII syntax + accented chars in comments/names)
            Ok(slice.iter().map(|&b| b as char).collect())
        }
    }
}
