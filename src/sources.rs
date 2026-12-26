use std::{
    collections::{HashMap, HashSet},
    env,
    ffi::OsStr,
    path::{Component, Path, PathBuf},
};

use anyhow::{Context, Result, anyhow};
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum SourceKind {
    Cwd,
    Lody,
    Gemini,
    Codex,
    Cursor,
    Claude,
    Windsurf,
    Conductor,
    Superset,
    T3,
    Emdash,
    Opencode,
    Vibe,
    Worktree,
    Tmp,
    Root,
}

impl SourceKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cwd => "cwd",
            Self::Lody => "lody",
            Self::Gemini => "gemini",
            Self::Codex => "codex",
            Self::Cursor => "cursor",
            Self::Claude => "claude",
            Self::Windsurf => "windsurf",
            Self::Conductor => "conductor",
            Self::Superset => "superset",
            Self::T3 => "t3",
            Self::Emdash => "emdash",
            Self::Opencode => "opencode",
            Self::Vibe => "vibe",
            Self::Worktree => "worktree",
            Self::Tmp => "tmp",
            Self::Root => "root",
        }
    }

    pub fn is_ephemeral(self) -> bool {
        !matches!(self, Self::Cwd | Self::Root)
    }

    pub fn parse_filter(input: &str) -> Result<Vec<Self>> {
        match input.trim().to_ascii_lowercase().as_str() {
            "cwd" => Ok(vec![Self::Cwd]),
            "lody" => Ok(vec![Self::Lody]),
            "gemini" | "antigravity" => Ok(vec![Self::Gemini]),
            "codex" => Ok(vec![Self::Codex]),
            "cursor" => Ok(vec![Self::Cursor]),
            "claude" => Ok(vec![Self::Claude]),
            "windsurf" => Ok(vec![Self::Windsurf]),
            "conductor" => Ok(vec![Self::Conductor]),
            "superset" | "paradev" => Ok(vec![Self::Superset]),
            "t3" => Ok(vec![Self::T3]),
            "emdash" => Ok(vec![Self::Emdash]),
            "opencode" => Ok(vec![Self::Opencode]),
            "vibe" | "vibe-kanban" => Ok(vec![Self::Vibe]),
            "worktree" | "worktrees" => Ok(vec![Self::Worktree]),
            "tmp" | "temp" => Ok(vec![Self::Tmp]),
            "root" => Ok(vec![Self::Root]),
            "agents" | "agent" => Ok(vec![
                Self::Lody,
                Self::Gemini,
                Self::Codex,
                Self::Cursor,
                Self::Claude,
                Self::Windsurf,
                Self::Conductor,
                Self::Superset,
                Self::T3,
                Self::Emdash,
                Self::Opencode,
                Self::Vibe,
                Self::Worktree,
            ]),
            other => Err(anyhow!(
                "unknown source filter {other:?}; expected one of: cwd, agents, lody, gemini, codex, cursor, claude, windsurf, conductor, superset, t3, emdash, opencode, vibe, worktree, tmp"
            )),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScanRoot {
    pub kind: SourceKind,
    pub path: PathBuf,
    pub require_owner_uid: bool,
    pub allow_parent_git: bool,
    /// When set, only `<path>/<session>/<nested_subdir>` directories are scanned.
    pub nested_subdir: Option<&'static str>,
    /// Enables fingerprint-verified non-git build cache detection under ephemeral/agent roots.
    pub allow_non_git_artifacts: bool,
}

impl ScanRoot {
    pub fn display_path(&self) -> PathBuf {
        match self.nested_subdir {
            Some(sub) => self.path.join("*").join(sub),
            None => self.path.clone(),
        }
    }

    pub fn matches_path(&self, target: &Path) -> bool {
        let Ok(rel) = target.strip_prefix(&self.path) else {
            return false;
        };
        match self.nested_subdir {
            None => true,
            Some(sub) => {
                let mut comps = rel.components();
                matches!(comps.next(), Some(Component::Normal(_)))
                    && matches!(comps.next(), Some(Component::Normal(c)) if c == OsStr::new(sub))
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct ScanPlan {
    pub walk_roots: Vec<ScanRoot>,
    pub attribution_roots: Vec<ScanRoot>,
    pub reverse_discover_worktrees: bool,
    pub exclude_paths: Vec<PathBuf>,
}

impl ScanPlan {
    pub fn classify_repo(&self, repo_root: &Path) -> (SourceKind, PathBuf) {
        let mut best: Option<&ScanRoot> = None;

        for root in &self.attribution_roots {
            if root.matches_path(repo_root) {
                match best {
                    None => best = Some(root),
                    Some(prev) => {
                        let prev_key = (prev.path.as_os_str().len(), prev.nested_subdir.is_some());
                        let curr_key = (root.path.as_os_str().len(), root.nested_subdir.is_some());
                        if curr_key > prev_key
                            || (curr_key == prev_key && prev.kind == SourceKind::Cwd)
                        {
                            best = Some(root);
                        }
                    }
                }
            }
        }

        if let Some(root) = best {
            (root.kind, root.path.clone())
        } else {
            let parent = repo_root
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| repo_root.to_path_buf());
            (SourceKind::Worktree, parent)
        }
    }

    pub fn is_excluded(&self, path: &Path) -> bool {
        self.exclude_paths.iter().any(|ex| path.starts_with(ex))
    }
}

pub fn build_scan_plan(
    explicit_roots: &[PathBuf],
    cwd_only: bool,
    source_filters: &[String],
    excludes: &[PathBuf],
) -> Result<ScanPlan> {
    let exclude_paths = excludes
        .iter()
        .map(|p| std::fs::canonicalize(p).unwrap_or_else(|_| p.clone()))
        .collect::<Vec<_>>();

    if !explicit_roots.is_empty() {
        let mut roots = Vec::with_capacity(explicit_roots.len());
        for raw in explicit_roots {
            let path =
                std::fs::canonicalize(raw).with_context(|| format!("invalid root: {raw:?}"))?;
            roots.push(ScanRoot {
                kind: SourceKind::Root,
                path,
                require_owner_uid: false,
                allow_parent_git: true,
                nested_subdir: None,
                allow_non_git_artifacts: false,
            });
        }
        let attribution_roots = dedup_roots(roots);
        let walk_roots = collapse_nested_roots(&attribution_roots);
        return Ok(ScanPlan {
            walk_roots,
            attribution_roots,
            reverse_discover_worktrees: false,
            exclude_paths,
        });
    }

    let cwd = env::current_dir().context("failed to determine current working directory")?;
    let cwd = std::fs::canonicalize(&cwd)
        .with_context(|| format!("failed to canonicalize current directory: {cwd:?}"))?;

    if cwd_only {
        let root = ScanRoot {
            kind: SourceKind::Cwd,
            path: cwd,
            require_owner_uid: false,
            allow_parent_git: true,
            nested_subdir: None,
            allow_non_git_artifacts: false,
        };
        return Ok(ScanPlan {
            walk_roots: vec![root.clone()],
            attribution_roots: vec![root],
            reverse_discover_worktrees: false,
            exclude_paths,
        });
    }

    let mut allowed_sources: Option<HashSet<SourceKind>> = None;
    if !source_filters.is_empty() {
        let mut set = HashSet::new();
        for raw in source_filters {
            for kind in SourceKind::parse_filter(raw)? {
                set.insert(kind);
            }
        }
        allowed_sources = Some(set);
    }

    let mut discovered = discover_default_roots(&cwd);
    if let Some(ref allowed) = allowed_sources {
        discovered.retain(|root| allowed.contains(&root.kind));
    }

    let attribution_roots = dedup_roots(discovered);
    let walk_roots = collapse_nested_roots(&attribution_roots);

    let reverse_discover_worktrees = match &allowed_sources {
        None => true,
        Some(allowed) => {
            allowed.contains(&SourceKind::Worktree) || allowed.contains(&SourceKind::Cwd)
        }
    };

    Ok(ScanPlan {
        walk_roots,
        attribution_roots,
        reverse_discover_worktrees,
        exclude_paths,
    })
}

pub fn user_home_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        env::var_os("USERPROFILE")
            .or_else(|| env::var_os("HOME"))
            .map(PathBuf::from)
    }
    #[cfg(not(windows))]
    {
        env::var_os("HOME").map(PathBuf::from)
    }
}

fn env_dir(name: &str) -> Option<PathBuf> {
    env::var_os(name)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

struct CandidateRoot {
    kind: SourceKind,
    path: PathBuf,
    require_owner_uid: bool,
    allow_parent_git: bool,
    nested_subdir: Option<&'static str>,
    allow_non_git_artifacts: bool,
}

impl CandidateRoot {
    fn new(kind: SourceKind, path: PathBuf) -> Self {
        Self {
            kind,
            path,
            require_owner_uid: false,
            allow_parent_git: false,
            nested_subdir: None,
            allow_non_git_artifacts: false,
        }
    }

    fn allow_parent_git(mut self) -> Self {
        self.allow_parent_git = true;
        self
    }

    #[cfg(unix)]
    fn require_owner_uid(mut self) -> Self {
        self.require_owner_uid = true;
        self
    }

    fn nested_subdir(mut self, subdir: &'static str) -> Self {
        self.nested_subdir = Some(subdir);
        self
    }

    fn allow_non_git_artifacts(mut self) -> Self {
        self.allow_non_git_artifacts = true;
        self
    }
}

fn discover_default_roots(cwd: &Path) -> Vec<ScanRoot> {
    let mut candidates: Vec<CandidateRoot> = Vec::new();

    // 1. Current working directory.
    candidates.push(CandidateRoot::new(SourceKind::Cwd, cwd.to_path_buf()).allow_parent_git());

    // 2. Curated AI coding agent worktree & clone subdirectories (never top-level dotdirs).
    if let Some(home) = user_home_dir() {
        // Lody
        let lody = home.join(".lody");
        candidates.push(CandidateRoot::new(SourceKind::Lody, lody.join("repos")));
        candidates.push(CandidateRoot::new(
            SourceKind::Lody,
            lody.join("security-worktrees"),
        ));

        // Gemini CLI & Antigravity
        let gemini = env_dir("GEMINI_CLI_HOME").unwrap_or_else(|| home.join(".gemini"));
        for sub in [
            "antigravity-cli/worktrees",
            "antigravity-acp/worktrees",
            "antigravity/worktrees",
            "antigravity-ide/worktrees",
        ] {
            candidates.push(CandidateRoot::new(SourceKind::Gemini, gemini.join(sub)));
        }
        // Only `<brain>/<session>/scratch` is ever scanned; never `.system_generated/`,
        // `.user_uploaded/`, markdown artifacts, or sibling `conversations/`.
        for sub in [
            "antigravity-cli/brain",
            "antigravity-acp/brain",
            "antigravity/brain",
            "antigravity-ide/brain",
        ] {
            candidates.push(
                CandidateRoot::new(SourceKind::Gemini, gemini.join(sub))
                    .nested_subdir("scratch")
                    .allow_non_git_artifacts(),
            );
        }
        for sub in ["sandbox", "tmp"] {
            candidates.push(
                CandidateRoot::new(SourceKind::Gemini, gemini.join(sub)).allow_non_git_artifacts(),
            );
        }

        // OpenAI Codex CLI & Desktop
        let codex = env_dir("CODEX_HOME").unwrap_or_else(|| home.join(".codex"));
        candidates.push(CandidateRoot::new(
            SourceKind::Codex,
            codex.join("worktrees"),
        ));
        candidates.push(
            CandidateRoot::new(SourceKind::Codex, codex.join(".tmp")).allow_non_git_artifacts(),
        );

        // Cursor
        candidates.push(CandidateRoot::new(
            SourceKind::Cursor,
            home.join(".cursor/worktrees"),
        ));

        // Claude Code / Claude Desktop / Claude Squad
        let claude = env_dir("CLAUDE_CONFIG_DIR").unwrap_or_else(|| home.join(".claude"));
        candidates.push(CandidateRoot::new(
            SourceKind::Claude,
            claude.join("worktrees"),
        ));
        candidates.push(CandidateRoot::new(
            SourceKind::Claude,
            home.join(".claude-worktrees"),
        ));
        candidates.push(CandidateRoot::new(
            SourceKind::Claude,
            home.join(".claude-squad/worktrees"),
        ));

        // Windsurf
        candidates.push(CandidateRoot::new(
            SourceKind::Windsurf,
            home.join(".windsurf/worktrees"),
        ));
        candidates.push(CandidateRoot::new(
            SourceKind::Windsurf,
            home.join("CascadeProjects"),
        ));

        // Conductor
        let conductor =
            env_dir("CONDUCTOR_ROOT_PATH").unwrap_or_else(|| home.join("conductor/workspaces"));
        candidates.push(CandidateRoot::new(SourceKind::Conductor, conductor));

        // Superset / Paradev
        candidates.push(CandidateRoot::new(
            SourceKind::Superset,
            home.join(".superset/worktrees"),
        ));
        candidates.push(CandidateRoot::new(
            SourceKind::Superset,
            home.join(".paradev/worktrees"),
        ));

        // T3 Code
        candidates.push(CandidateRoot::new(
            SourceKind::T3,
            home.join(".t3/worktrees"),
        ));

        // Emdash
        candidates.push(CandidateRoot::new(
            SourceKind::Emdash,
            home.join("emdash/worktrees"),
        ));

        // OpenCode
        let opencode_base = env_dir("XDG_DATA_HOME")
            .map(|d| d.join("opencode"))
            .or_else(|| {
                #[cfg(windows)]
                {
                    env_dir("LOCALAPPDATA").map(|d| d.join("opencode"))
                }
                #[cfg(not(windows))]
                {
                    Some(home.join(".local/share/opencode"))
                }
            });
        if let Some(opencode) = opencode_base {
            candidates.push(CandidateRoot::new(
                SourceKind::Opencode,
                opencode.join("worktree"),
            ));
            candidates.push(CandidateRoot::new(
                SourceKind::Opencode,
                opencode.join("repos"),
            ));
        }
    }

    // Vibe Kanban worktrees inside OS temp dir (narrow subpath only; never scan all of /var/folders).
    let os_tmp = env::temp_dir();
    candidates.push(CandidateRoot::new(
        SourceKind::Vibe,
        os_tmp.join("vibe-kanban/worktrees"),
    ));
    #[cfg(unix)]
    {
        candidates.push(
            CandidateRoot::new(
                SourceKind::Vibe,
                PathBuf::from("/var/tmp/vibe-kanban/worktrees"),
            )
            .require_owner_uid(),
        );
    }

    // 3. System temporary directories (strictly owner-UID filtered on Unix; never /var/folders root).
    #[cfg(unix)]
    {
        candidates.push(
            CandidateRoot::new(SourceKind::Tmp, PathBuf::from("/tmp"))
                .require_owner_uid()
                .allow_non_git_artifacts(),
        );
        candidates.push(
            CandidateRoot::new(SourceKind::Tmp, PathBuf::from("/var/tmp"))
                .require_owner_uid()
                .allow_non_git_artifacts(),
        );
    }
    #[cfg(windows)]
    {
        candidates.push(CandidateRoot::new(SourceKind::Tmp, os_tmp).allow_non_git_artifacts());
    }

    let mut roots = Vec::new();
    for candidate in candidates {
        if !candidate.path.is_dir() {
            continue;
        }
        let Ok(canon) = std::fs::canonicalize(&candidate.path) else {
            continue;
        };
        roots.push(ScanRoot {
            kind: candidate.kind,
            path: canon,
            require_owner_uid: candidate.require_owner_uid,
            allow_parent_git: candidate.allow_parent_git,
            nested_subdir: candidate.nested_subdir,
            allow_non_git_artifacts: candidate.allow_non_git_artifacts,
        });
    }

    roots
}

fn dedup_roots(roots: Vec<ScanRoot>) -> Vec<ScanRoot> {
    let mut seen_paths: HashMap<(PathBuf, Option<&'static str>), usize> = HashMap::new();
    #[cfg(unix)]
    let mut seen_dev_ino: HashMap<(u64, u64, Option<&'static str>), usize> = HashMap::new();

    let mut out: Vec<ScanRoot> = Vec::new();
    for root in roots {
        let path_key = (root.path.clone(), root.nested_subdir);
        if let Some(&idx) = seen_paths.get(&path_key) {
            if out[idx].kind == SourceKind::Cwd && root.kind != SourceKind::Cwd {
                let allow_parent_git = out[idx].allow_parent_git || root.allow_parent_git;
                out[idx] = ScanRoot {
                    allow_parent_git,
                    ..root
                };
            }
            continue;
        }
        #[cfg(unix)]
        let dev_ino_key = {
            use std::os::unix::fs::MetadataExt;
            std::fs::metadata(&root.path)
                .ok()
                .map(|meta| (meta.dev(), meta.ino(), root.nested_subdir))
        };
        #[cfg(unix)]
        if let Some(key) = dev_ino_key
            && let Some(&idx) = seen_dev_ino.get(&key)
        {
            if out[idx].kind == SourceKind::Cwd && root.kind != SourceKind::Cwd {
                let allow_parent_git = out[idx].allow_parent_git || root.allow_parent_git;
                out[idx] = ScanRoot {
                    allow_parent_git,
                    ..root
                };
            }
            continue;
        }

        let idx = out.len();
        seen_paths.insert(path_key, idx);
        #[cfg(unix)]
        if let Some(key) = dev_ino_key {
            seen_dev_ino.insert(key, idx);
        }
        out.push(root);
    }
    out
}

fn collapse_nested_roots(roots: &[ScanRoot]) -> Vec<ScanRoot> {
    let home = user_home_dir().and_then(|h| std::fs::canonicalize(h).ok());
    let mut sorted = roots.to_vec();
    // Shorter paths first (and direct roots before nested_subdir roots at equal path)
    // so ancestors come before descendants.
    sorted.sort_by(|a, b| {
        (a.path.as_os_str().len(), a.nested_subdir.is_some())
            .cmp(&(b.path.as_os_str().len(), b.nested_subdir.is_some()))
            .then_with(|| a.path.cmp(&b.path))
    });

    let mut collapsed: Vec<ScanRoot> = Vec::new();
    for root in sorted {
        let already_covered = collapsed.iter().any(|existing| {
            // Never collapse curated agent/worktree subpaths into `$HOME`, because
            // scanning `$HOME` itself prunes top-level dotdirs (`.gemini`, `.codex`, `.lody`, etc.).
            if home.as_deref() == Some(existing.path.as_path()) && root.kind != SourceKind::Cwd {
                return false;
            }
            existing.matches_path(&root.path)
                && (!existing.require_owner_uid || root.require_owner_uid)
                && (existing.allow_non_git_artifacts || !root.allow_non_git_artifacts)
        });
        if !already_covered {
            collapsed.push(root);
        }
    }
    collapsed
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_root(kind: SourceKind, path: &str) -> ScanRoot {
        ScanRoot {
            kind,
            path: PathBuf::from(path),
            require_owner_uid: false,
            allow_parent_git: false,
            nested_subdir: None,
            allow_non_git_artifacts: false,
        }
    }

    #[test]
    fn classify_repo_prefers_most_specific_root() {
        let plan = ScanPlan {
            walk_roots: vec![],
            attribution_roots: vec![
                ScanRoot {
                    allow_parent_git: true,
                    ..test_root(SourceKind::Cwd, "/Users/dev")
                },
                test_root(SourceKind::Lody, "/Users/dev/.lody/repos"),
                test_root(
                    SourceKind::Gemini,
                    "/Users/dev/.gemini/antigravity-cli/worktrees",
                ),
            ],
            reverse_discover_worktrees: true,
            exclude_paths: vec![],
        };

        let (kind, _) = plan.classify_repo(Path::new("/Users/dev/.lody/repos/foo/worktrees/1"));
        assert_eq!(kind, SourceKind::Lody);

        let (kind, _) = plan.classify_repo(Path::new(
            "/Users/dev/.gemini/antigravity-cli/worktrees/abc/sub",
        ));
        assert_eq!(kind, SourceKind::Gemini);

        let (kind, _) = plan.classify_repo(Path::new("/Users/dev/code/my-app"));
        assert_eq!(kind, SourceKind::Cwd);

        let (kind, _) = plan.classify_repo(Path::new("/other/custom/wt"));
        assert_eq!(kind, SourceKind::Worktree);
    }

    #[test]
    fn scan_root_matches_path_and_display_path_for_brain_scratch() {
        let root = ScanRoot {
            nested_subdir: Some("scratch"),
            allow_non_git_artifacts: true,
            ..test_root(
                SourceKind::Gemini,
                "/Users/dev/.gemini/antigravity-cli/brain",
            )
        };

        assert_eq!(
            root.display_path(),
            PathBuf::from("/Users/dev/.gemini/antigravity-cli/brain/*/scratch")
        );
        assert!(root.matches_path(Path::new(
            "/Users/dev/.gemini/antigravity-cli/brain/conv-1/scratch"
        )));
        assert!(root.matches_path(Path::new(
            "/Users/dev/.gemini/antigravity-cli/brain/conv-1/scratch/repo"
        )));
        assert!(!root.matches_path(Path::new("/Users/dev/.gemini/antigravity-cli/brain")));
        assert!(!root.matches_path(Path::new(
            "/Users/dev/.gemini/antigravity-cli/brain/conv-1/.system_generated"
        )));
        assert!(!root.matches_path(Path::new(
            "/Users/dev/.gemini/antigravity-cli/brain/conv-1/nested/scratch"
        )));
    }

    #[test]
    fn classify_repo_and_collapse_handle_cwd_at_brain_dir() {
        let cwd_brain = ScanRoot {
            allow_parent_git: true,
            ..test_root(SourceKind::Cwd, "/Users/dev/.gemini/antigravity-cli/brain")
        };
        let gemini_scratch = ScanRoot {
            nested_subdir: Some("scratch"),
            allow_non_git_artifacts: true,
            ..test_root(
                SourceKind::Gemini,
                "/Users/dev/.gemini/antigravity-cli/brain",
            )
        };

        let plan = ScanPlan {
            walk_roots: vec![],
            attribution_roots: vec![cwd_brain.clone(), gemini_scratch.clone()],
            reverse_discover_worktrees: false,
            exclude_paths: vec![],
        };
        assert_eq!(
            plan.classify_repo(Path::new(
                "/Users/dev/.gemini/antigravity-cli/brain/conv-1/scratch/cargo-android"
            ))
            .0,
            SourceKind::Gemini
        );
        assert_eq!(
            plan.classify_repo(Path::new(
                "/Users/dev/.gemini/antigravity-cli/brain/conv-1/other"
            ))
            .0,
            SourceKind::Cwd
        );

        let collapsed = collapse_nested_roots(&[cwd_brain, gemini_scratch]);
        assert_eq!(collapsed.len(), 2);
        assert!(collapsed.iter().any(|r| r.nested_subdir == Some("scratch")));
    }

    #[test]
    fn dedup_roots_keeps_nested_subdir_distinct_and_upgrades_cwd() {
        let dir =
            std::env::temp_dir().join(format!("offcut-dedup-roots-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let canon = std::fs::canonicalize(&dir).unwrap();

        let cwd_root = ScanRoot {
            kind: SourceKind::Cwd,
            path: canon.clone(),
            require_owner_uid: false,
            allow_parent_git: true,
            nested_subdir: None,
            allow_non_git_artifacts: false,
        };
        let gemini_direct = ScanRoot {
            kind: SourceKind::Gemini,
            path: canon.clone(),
            require_owner_uid: false,
            allow_parent_git: false,
            nested_subdir: None,
            allow_non_git_artifacts: true,
        };
        let gemini_scratch = ScanRoot {
            kind: SourceKind::Gemini,
            path: canon.clone(),
            require_owner_uid: false,
            allow_parent_git: false,
            nested_subdir: Some("scratch"),
            allow_non_git_artifacts: true,
        };

        let deduped = dedup_roots(vec![cwd_root, gemini_direct, gemini_scratch]);
        assert_eq!(deduped.len(), 2);
        assert_eq!(deduped[0].kind, SourceKind::Gemini);
        assert!(deduped[0].allow_parent_git);
        assert!(deduped[0].allow_non_git_artifacts);
        assert_eq!(deduped[0].nested_subdir, None);
        assert_eq!(deduped[1].kind, SourceKind::Gemini);
        assert_eq!(deduped[1].nested_subdir, Some("scratch"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn collapse_nested_roots_avoids_duplicate_walks() {
        let roots = vec![
            test_root(SourceKind::Lody, "/Users/dev/.lody/repos"),
            ScanRoot {
                allow_parent_git: true,
                ..test_root(SourceKind::Cwd, "/Users/dev/.lody/repos/a/worktrees/b")
            },
            ScanRoot {
                require_owner_uid: true,
                ..test_root(SourceKind::Tmp, "/private/tmp")
            },
        ];
        let collapsed = collapse_nested_roots(&roots);
        assert_eq!(collapsed.len(), 2);
        assert_eq!(collapsed[0].path, PathBuf::from("/private/tmp"));
        assert_eq!(collapsed[1].path, PathBuf::from("/Users/dev/.lody/repos"));
    }

    #[test]
    fn parse_source_filter_supports_groups_and_aliases() {
        let agents = SourceKind::parse_filter("agents").unwrap();
        assert!(agents.contains(&SourceKind::Gemini));
        assert!(agents.contains(&SourceKind::Codex));
        assert!(agents.contains(&SourceKind::Lody));
        assert!(!agents.contains(&SourceKind::Cwd));
        assert!(!agents.contains(&SourceKind::Tmp));

        assert_eq!(
            SourceKind::parse_filter("antigravity").unwrap(),
            vec![SourceKind::Gemini]
        );
        assert_eq!(
            SourceKind::parse_filter("paradev").unwrap(),
            vec![SourceKind::Superset]
        );
        assert!(SourceKind::parse_filter("nonexistent").is_err());
    }
}
