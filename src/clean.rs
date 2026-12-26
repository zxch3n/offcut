use std::{
    collections::{HashMap, HashSet},
    ffi::OsStr,
    fs, io,
    path::{Path, PathBuf},
    sync::mpsc,
    thread,
};

use anyhow::anyhow;
use rayon::prelude::*;

use crate::{
    activity::{available_disk_bytes, macos_local_snapshots_count},
    git::filter_cleanable_artifacts,
    report::RepoReport,
    scan::{ArtifactKind, is_ephemeral_project_artifact, is_standalone_cargo_target_dir},
    sources::SourceKind,
};

/// On Unix, directories at or above this size use the parallel deletion walker.
#[cfg(unix)]
const SHARD_THRESHOLD_BYTES: u64 = 16 * 1024 * 1024;
/// Directory trees with at least this many entries are deleted with the
/// parallel walker even when their physical size is small (hardlinked `pnpm`
/// `node_modules` trees can report almost zero deduplicated bytes while still
/// containing hundreds of thousands of entries).
#[cfg(unix)]
const SHARD_THRESHOLD_ENTRIES: u64 = 2_000;
/// Within one directory, unlink files concurrently once there are this many.
#[cfg(unix)]
const FILE_PARALLEL_THRESHOLD: usize = 32;
/// Bound memory on directories with millions of files by flushing in batches.
#[cfg(unix)]
const FILE_BATCH_SIZE: usize = 512;

#[derive(Debug, Clone)]
pub struct DeleteTarget {
    pub source: SourceKind,
    pub repo_root: PathBuf,
    pub path: PathBuf,
    pub kind: ArtifactKind,
    pub planned_bytes: u64,
    pub planned_entries: u64,
    pub require_owner_uid: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct DeleteProgress {
    pub processed: usize,
    pub total: usize,
    pub deleted_paths: usize,
    pub deleted_bytes: u64,
    pub skipped_paths: usize,
    pub error_count: usize,
}

#[derive(Debug, Default)]
pub struct DeleteSummary {
    pub planned_paths: usize,
    pub planned_bytes: u64,
    pub deleted_paths: usize,
    pub deleted_bytes: u64,
    pub skipped_paths: usize,
    pub disk_free_delta_bytes: Option<i64>,
    pub macos_local_snapshots: Option<usize>,
    pub deleted_node_modules_bytes: u64,
    pub errors: Vec<(PathBuf, anyhow::Error)>,
}

pub fn plan_delete_targets<'a, I>(reports: I) -> Vec<DeleteTarget>
where
    I: IntoIterator<Item = (&'a RepoReport, bool)>,
{
    let mut targets = Vec::new();
    for (report, is_selected) in reports {
        if !is_selected {
            continue;
        }

        for artifact in &report.artifacts {
            targets.push(DeleteTarget {
                source: report.source,
                repo_root: report.repo_root.clone(),
                path: artifact.path.clone(),
                kind: artifact.kind,
                planned_bytes: artifact.stats.size_bytes,
                planned_entries: artifact.stats.entries,
                require_owner_uid: report.require_owner_uid,
            });
        }
    }
    targets.sort_by(|a, b| a.path.cmp(&b.path));
    targets.dedup_by(|a, b| a.path == b.path);
    targets
}

/// Choose a bounded concurrency level for filesystem deletions.
///
/// Deleting a metadata-heavy tree is not CPU-bound: on APFS, too many workers
/// contend on the container metadata lock and regress wall-clock throughput
/// (benchmarked on 300k files: 4 workers ~7.3s, 8 workers ~10s, 12 workers ~17s).
/// Keep the default modest, and let `--threads` override it for unusual setups.
fn delete_worker_count(requested: Option<usize>) -> usize {
    if let Some(n) = requested {
        return n.max(1);
    }
    let cpus = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    #[cfg(target_os = "macos")]
    let cap = 4usize;
    #[cfg(not(target_os = "macos"))]
    let cap = 12usize;
    cpus.clamp(2, cap)
}

enum TargetOutcome {
    Deleted { bytes: u64, is_node_modules: bool },
    Skipped,
    SkippedWithError(PathBuf, anyhow::Error),
    DeleteError(PathBuf, anyhow::Error),
    DryRun,
    Canceled,
}

pub fn execute_delete_with_progress<C, F>(
    targets: &[DeleteTarget],
    dry_run: bool,
    worker_threads: Option<usize>,
    should_cancel: C,
    mut on_progress: F,
) -> DeleteSummary
where
    C: Fn() -> bool + Sync,
    F: FnMut(DeleteProgress),
{
    let planned_bytes = targets.iter().map(|t| t.planned_bytes).sum::<u64>();
    let total = targets.len();
    let mut summary = DeleteSummary {
        planned_paths: total,
        planned_bytes,
        ..DeleteSummary::default()
    };

    if targets.is_empty() {
        return summary;
    }

    let probe_path = targets.first().map(|t| t.repo_root.as_path());
    let free_before = if !dry_run {
        probe_path.and_then(available_disk_bytes)
    } else {
        None
    };

    let mut processed = 0usize;
    let mut apply_outcome =
        |outcome: TargetOutcome, summary: &mut DeleteSummary, on_progress: &mut F| {
            match outcome {
                TargetOutcome::Canceled => return,
                TargetOutcome::Deleted {
                    bytes,
                    is_node_modules,
                } => {
                    summary.deleted_paths += 1;
                    summary.deleted_bytes = summary.deleted_bytes.saturating_add(bytes);
                    if is_node_modules {
                        summary.deleted_node_modules_bytes =
                            summary.deleted_node_modules_bytes.saturating_add(bytes);
                    }
                }
                TargetOutcome::Skipped => {
                    summary.skipped_paths += 1;
                }
                TargetOutcome::SkippedWithError(path, err) => {
                    summary.skipped_paths += 1;
                    summary.errors.push((path, err));
                }
                TargetOutcome::DeleteError(path, err) => {
                    summary.errors.push((path, err));
                }
                TargetOutcome::DryRun => {}
            }
            processed += 1;
            emit_progress(on_progress, processed, total, summary);
        };

    // Phase 1: Fast local metadata & blocked-path check, splitting git vs non-git targets.
    let mut git_by_repo: HashMap<&Path, Vec<&DeleteTarget>> = HashMap::new();
    let mut non_git_targets: Vec<&DeleteTarget> = Vec::new();
    for target in targets {
        if should_cancel() {
            break;
        }
        if is_blocked_path(&target.path) {
            apply_outcome(
                TargetOutcome::SkippedWithError(
                    target.path.clone(),
                    anyhow!("refusing to delete blocked path"),
                ),
                &mut summary,
                &mut on_progress,
            );
            continue;
        }
        match verify_target_metadata(&target.path, target.require_owner_uid) {
            Ok(TargetCheck::Ready) => match target.kind {
                ArtifactKind::GitIgnored => {
                    git_by_repo
                        .entry(target.repo_root.as_path())
                        .or_default()
                        .push(target);
                }
                ArtifactKind::CargoTargetDir | ArtifactKind::EphemeralProjectArtifact => {
                    non_git_targets.push(target);
                }
            },
            Ok(TargetCheck::Missing) => {
                apply_outcome(TargetOutcome::Skipped, &mut summary, &mut on_progress);
            }
            Err(err) => {
                apply_outcome(
                    TargetOutcome::SkippedWithError(target.path.clone(), err),
                    &mut summary,
                    &mut on_progress,
                );
            }
        }
    }

    if should_cancel() || (git_by_repo.is_empty() && non_git_targets.is_empty()) {
        return summary;
    }

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(delete_worker_count(worker_threads))
        .build()
        .ok();

    // Phase 2: Batched, parallel Git verification (`git check-ignore` + `git ls-files`)
    // — at most 2 `git` calls per repo — plus re-verification of non-git fingerprints right
    // before deletion.
    let repo_batches: Vec<(&Path, Vec<&DeleteTarget>)> = git_by_repo.into_iter().collect();
    let verify_all = || {
        let mut results: Vec<(&DeleteTarget, bool)> = repo_batches
            .par_iter()
            .flat_map_iter(|(repo_root, repo_targets)| {
                if should_cancel() {
                    return Vec::new();
                }
                let candidate_paths: Vec<PathBuf> =
                    repo_targets.iter().map(|t| t.path.clone()).collect();
                let cleanable: HashSet<PathBuf> =
                    filter_cleanable_artifacts(repo_root, &candidate_paths)
                        .into_iter()
                        .collect();

                repo_targets
                    .iter()
                    .map(|target| (*target, cleanable.contains(&target.path)))
                    .collect::<Vec<_>>()
            })
            .collect();

        let non_git_results: Vec<(&DeleteTarget, bool)> = non_git_targets
            .par_iter()
            .filter_map(|target| {
                if should_cancel() {
                    return None;
                }
                let is_cleanable = match target.kind {
                    ArtifactKind::CargoTargetDir => is_standalone_cargo_target_dir(&target.path),
                    ArtifactKind::EphemeralProjectArtifact => {
                        is_ephemeral_project_artifact(&target.repo_root, &target.path)
                    }
                    ArtifactKind::GitIgnored => false,
                };
                Some((*target, is_cleanable))
            })
            .collect();

        results.extend(non_git_results);
        results
    };

    let verified_results = match &pool {
        Some(p) => p.install(verify_all),
        None => verify_all(),
    };

    let mut verified_targets: Vec<&DeleteTarget> = Vec::with_capacity(verified_results.len());
    for (target, is_cleanable) in verified_results {
        if !is_cleanable {
            apply_outcome(TargetOutcome::Skipped, &mut summary, &mut on_progress);
        } else if dry_run {
            apply_outcome(TargetOutcome::DryRun, &mut summary, &mut on_progress);
        } else {
            verified_targets.push(target);
        }
    }

    if dry_run || should_cancel() || verified_targets.is_empty() {
        return summary;
    }

    // Phase 3: Longest-Processing-Time-First parallel deletion. Entry count is
    // the better cost estimate for metadata-bound deletes: a hardlink-deduped
    // pnpm tree can have tiny bytes but hundreds of thousands of entries.
    verified_targets.sort_by(|a, b| {
        b.planned_entries
            .cmp(&a.planned_entries)
            .then_with(|| b.planned_bytes.cmp(&a.planned_bytes))
            .then_with(|| a.path.cmp(&b.path))
    });

    let (tx, rx) = mpsc::channel::<TargetOutcome>();
    thread::scope(|scope| {
        let cancel_ref = &should_cancel;
        let pool_ref = pool.as_ref();
        let targets_ref = &verified_targets;

        scope.spawn(move || {
            let run_deletes = || {
                targets_ref.par_iter().for_each_with(tx, |sender, target| {
                    if cancel_ref() {
                        let _ = sender.send(TargetOutcome::Canceled);
                        return;
                    }
                    // Final symlink/ownership re-check right before unlinking.
                    let outcome =
                        match verify_target_metadata(&target.path, target.require_owner_uid) {
                            Ok(TargetCheck::Ready) => {
                                match remove_dir_all_fast(
                                    &target.path,
                                    target.planned_bytes,
                                    target.planned_entries,
                                    cancel_ref,
                                ) {
                                    Ok(RemoveStatus::Removed) => TargetOutcome::Deleted {
                                        bytes: target.planned_bytes,
                                        is_node_modules: target.path.file_name()
                                            == Some(OsStr::new("node_modules")),
                                    },
                                    Ok(RemoveStatus::NotFound) => TargetOutcome::Skipped,
                                    Ok(RemoveStatus::Canceled) => TargetOutcome::Canceled,
                                    Err(err) => {
                                        TargetOutcome::DeleteError(target.path.clone(), err.into())
                                    }
                                }
                            }
                            Ok(TargetCheck::Missing) => TargetOutcome::Skipped,
                            Err(err) => TargetOutcome::SkippedWithError(target.path.clone(), err),
                        };
                    let _ = sender.send(outcome);
                });
            };

            match pool_ref {
                Some(p) => p.install(run_deletes),
                None => run_deletes(),
            }
        });

        for outcome in rx {
            apply_outcome(outcome, &mut summary, &mut on_progress);
        }
    });

    if summary.deleted_paths > 0
        && let (Some(before), Some(after)) =
            (free_before, probe_path.and_then(available_disk_bytes))
    {
        let delta = (after as i128 - before as i128).clamp(i64::MIN as i128, i64::MAX as i128);
        summary.disk_free_delta_bytes = Some(delta as i64);

        // On macOS, if we deleted >= 500 MiB yet free disk space barely moved,
        // check read-only for Time Machine local snapshots so we can explain why.
        const SNAPSHOT_HINT_THRESHOLD: u64 = 500 * 1024 * 1024;
        if summary.deleted_bytes >= SNAPSHOT_HINT_THRESHOLD
            && delta < (summary.deleted_bytes as i128 / 2)
            && let Some(count) = macos_local_snapshots_count()
            && count > 0
        {
            summary.macos_local_snapshots = Some(count);
        }
    }

    summary
}

enum RemoveStatus {
    Removed,
    NotFound,
    Canceled,
}

/// Removes a directory tree quickly by walking it recursively on a Rayon pool.
///
/// Deletion cost is dominated by the number of directory entries, not by their
/// physical size: hardlink-deduplicated `pnpm` trees can report almost zero
/// bytes while still containing hundreds of thousands of entries. We therefore
/// use the entry count from the scan to decide when the parallel walker is worth
/// its overhead, and parallelize both sibling directories and large groups of
/// files inside a single directory.
///
/// Symlink safety is preserved by only trusting `DirEntry::file_type()` (which
/// reports the link itself, never its target) and unlinking non-directories.
fn remove_dir_all_fast<C: Fn() -> bool + Sync>(
    root: &Path,
    planned_bytes: u64,
    planned_entries: u64,
    should_cancel: &C,
) -> io::Result<RemoveStatus> {
    #[cfg(not(unix))]
    let _ = (planned_bytes, planned_entries);

    if should_cancel() {
        return Ok(RemoveStatus::Canceled);
    }

    #[cfg(unix)]
    if planned_bytes >= SHARD_THRESHOLD_BYTES || planned_entries >= SHARD_THRESHOLD_ENTRIES {
        return match remove_tree_parallel(root, should_cancel) {
            Ok(()) => Ok(RemoveStatus::Removed),
            Err(err) if err.kind() == io::ErrorKind::Interrupted && should_cancel() => {
                Ok(RemoveStatus::Canceled)
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(RemoveStatus::NotFound),
            Err(err) => Err(err),
        };
    }

    match fs::remove_dir_all(root) {
        Ok(()) => Ok(RemoveStatus::Removed),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(RemoveStatus::NotFound),
        Err(err) => Err(err),
    }
}

#[cfg(unix)]
fn remove_tree_parallel<C: Fn() -> bool + Sync>(root: &Path, should_cancel: &C) -> io::Result<()> {
    // Let the caller distinguish "root vanished before we started" (skip)
    // from "a child vanished while deleting" (safe to ignore).
    let meta = fs::symlink_metadata(root)?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        // Never follow a symlink. Verified targets are directories, but a race
        // must not turn this into "delete whatever the link points at".
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "refusing to delete non-directory path",
        ));
    }
    remove_dir_tree(root, should_cancel)
}

#[cfg(unix)]
fn remove_dir_tree<C: Fn() -> bool + Sync>(dir: &Path, should_cancel: &C) -> io::Result<()> {
    if should_cancel() {
        return Err(canceled_error());
    }

    let mut subdirs = Vec::new();
    let mut files = Vec::new();
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(err),
    };

    for entry in entries {
        if should_cancel() {
            return Err(canceled_error());
        }
        let entry = match entry {
            Ok(entry) => entry,
            Err(err) if err.kind() == io::ErrorKind::NotFound => continue,
            Err(err) => return Err(err),
        };
        let file_type = match entry.file_type() {
            Ok(file_type) => file_type,
            Err(err) if err.kind() == io::ErrorKind::NotFound => continue,
            Err(err) => return Err(err),
        };
        if file_type.is_dir() && !file_type.is_symlink() {
            subdirs.push(entry.path());
        } else {
            files.push(entry.path());
            if files.len() >= FILE_BATCH_SIZE {
                remove_file_batch(&mut files, should_cancel)?;
            }
        }
    }
    remove_file_batch(&mut files, should_cancel)?;

    if subdirs.len() > 1 {
        subdirs
            .par_iter()
            .try_for_each(|path| remove_dir_tree(path, should_cancel))?;
    } else {
        for path in &subdirs {
            remove_dir_tree(path, should_cancel)?;
        }
    }

    match fs::remove_dir(dir) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err),
    }
}

#[cfg(unix)]
fn remove_file_batch<C: Fn() -> bool + Sync>(
    files: &mut Vec<PathBuf>,
    should_cancel: &C,
) -> io::Result<()> {
    if files.len() >= FILE_PARALLEL_THRESHOLD {
        files
            .par_iter()
            .try_for_each(|path| remove_one_file(path, should_cancel))?;
    } else {
        for path in files.iter() {
            remove_one_file(path, should_cancel)?;
        }
    }
    files.clear();
    Ok(())
}

#[cfg(unix)]
fn remove_one_file<C: Fn() -> bool + Sync>(path: &Path, should_cancel: &C) -> io::Result<()> {
    if should_cancel() {
        return Err(canceled_error());
    }
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err),
    }
}

#[cfg(unix)]
fn canceled_error() -> io::Error {
    io::Error::new(io::ErrorKind::Interrupted, "deletion canceled")
}

fn emit_progress<F: FnMut(DeleteProgress)>(
    on_progress: &mut F,
    processed: usize,
    total: usize,
    summary: &DeleteSummary,
) {
    on_progress(DeleteProgress {
        processed,
        total,
        deleted_paths: summary.deleted_paths,
        deleted_bytes: summary.deleted_bytes,
        skipped_paths: summary.skipped_paths,
        error_count: summary.errors.len(),
    });
}

enum TargetCheck {
    Ready,
    Missing,
}

fn verify_target_metadata(path: &Path, require_owner_uid: bool) -> anyhow::Result<TargetCheck> {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(TargetCheck::Missing),
        Err(err) => return Err(err.into()),
    };

    if meta.file_type().is_symlink() {
        return Err(anyhow!("refusing to delete symlink"));
    }
    if !meta.is_dir() {
        return Err(anyhow!("refusing to delete non-directory path"));
    }

    #[cfg(unix)]
    if require_owner_uid {
        use std::os::unix::fs::MetadataExt;
        let euid = unsafe { libc::geteuid() as u32 };
        if meta.uid() != euid {
            return Err(anyhow!(
                "refusing to delete directory owned by another user"
            ));
        }
    }
    #[cfg(not(unix))]
    let _ = require_owner_uid;

    Ok(TargetCheck::Ready)
}

fn is_blocked_path(path: &Path) -> bool {
    path.file_name().is_some_and(|name| {
        name == OsStr::new(".git")
            || name == OsStr::new(".system_generated")
            || name == OsStr::new(".user_uploaded")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn entry_count_triggers_parallel_delete_even_for_tiny_physical_size() {
        let base = std::env::temp_dir().join(format!(
            "offcut-clean-entry-threshold-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        let victim = base.join("node_modules");
        fs::create_dir_all(victim.join(".pnpm/pkg/lib")).unwrap();
        for i in 0..64 {
            fs::write(victim.join(format!(".pnpm/pkg/lib/f{i}.js")), b"x").unwrap();
        }

        let status = remove_dir_all_fast(&victim, 0, SHARD_THRESHOLD_ENTRIES, &|| false).unwrap();
        assert!(matches!(status, RemoveStatus::Removed));
        assert!(!victim.exists());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn sharded_delete_removes_nested_tree_without_following_symlinks() {
        let base =
            std::env::temp_dir().join(format!("offcut-clean-shard-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let outside = base.join("outside_keep");
        let victim = base.join("target");
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("precious.txt"), b"do not delete").unwrap();

        for sub in ["debug/deps", "debug/incremental", "release/build"] {
            let dir = victim.join(sub);
            fs::create_dir_all(&dir).unwrap();
            for i in 0..10 {
                fs::write(dir.join(format!("file-{i}.o")), b"artifact").unwrap();
            }
        }

        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside, victim.join("link_to_outside")).unwrap();

        let status = remove_dir_all_fast(&victim, 32 * 1024 * 1024, 0, &|| false).unwrap();
        assert!(matches!(status, RemoveStatus::Removed));
        assert!(!victim.exists());
        assert!(outside.join("precious.txt").exists());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn non_git_targets_are_reverified_before_deletion() {
        let base =
            std::env::temp_dir().join(format!("offcut-clean-nongit-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);

        let cargo_tag = "Signature: 8a477f597d28d172789f06886806bc55\n# This file is a cache directory tag created by cargo.\n";
        let cargo_valid = base.join("cargo-android");
        fs::create_dir_all(cargo_valid.join("debug")).unwrap();
        fs::write(cargo_valid.join("CACHEDIR.TAG"), cargo_tag).unwrap();

        let cargo_missing_tag = base.join("cargo-stale");
        fs::create_dir_all(cargo_missing_tag.join("debug")).unwrap();

        let proj_valid = base.join("proj-valid");
        fs::create_dir_all(proj_valid.join("node_modules")).unwrap();
        fs::write(proj_valid.join("package.json"), "{}\n").unwrap();

        let proj_missing_manifest = base.join("proj-no-manifest");
        fs::create_dir_all(proj_missing_manifest.join("node_modules")).unwrap();

        let proj_turned_git = base.join("proj-turned-git");
        fs::create_dir_all(proj_turned_git.join("target")).unwrap();
        fs::create_dir_all(proj_turned_git.join(".git")).unwrap();
        fs::write(proj_turned_git.join("Cargo.toml"), "[package]\n").unwrap();

        let targets = vec![
            DeleteTarget {
                source: SourceKind::Gemini,
                repo_root: cargo_valid.clone(),
                path: cargo_valid.clone(),
                kind: ArtifactKind::CargoTargetDir,
                planned_bytes: 0,
                planned_entries: 1,
                require_owner_uid: false,
            },
            DeleteTarget {
                source: SourceKind::Gemini,
                repo_root: cargo_missing_tag.clone(),
                path: cargo_missing_tag.clone(),
                kind: ArtifactKind::CargoTargetDir,
                planned_bytes: 0,
                planned_entries: 1,
                require_owner_uid: false,
            },
            DeleteTarget {
                source: SourceKind::Gemini,
                repo_root: proj_valid.clone(),
                path: proj_valid.join("node_modules"),
                kind: ArtifactKind::EphemeralProjectArtifact,
                planned_bytes: 0,
                planned_entries: 1,
                require_owner_uid: false,
            },
            DeleteTarget {
                source: SourceKind::Gemini,
                repo_root: proj_missing_manifest.clone(),
                path: proj_missing_manifest.join("node_modules"),
                kind: ArtifactKind::EphemeralProjectArtifact,
                planned_bytes: 0,
                planned_entries: 1,
                require_owner_uid: false,
            },
            DeleteTarget {
                source: SourceKind::Gemini,
                repo_root: proj_turned_git.clone(),
                path: proj_turned_git.join("target"),
                kind: ArtifactKind::EphemeralProjectArtifact,
                planned_bytes: 0,
                planned_entries: 1,
                require_owner_uid: false,
            },
        ];

        let summary = execute_delete_with_progress(&targets, false, Some(2), || false, |_| {});
        assert_eq!(summary.deleted_paths, 2);
        assert_eq!(summary.skipped_paths, 3);
        assert!(summary.errors.is_empty());

        assert!(!cargo_valid.exists());
        assert!(cargo_missing_tag.exists());
        assert!(!proj_valid.join("node_modules").exists());
        assert!(proj_valid.join("package.json").is_file());
        assert!(proj_missing_manifest.join("node_modules").exists());
        assert!(proj_turned_git.join("target").exists());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn blocked_paths_protect_git_and_antigravity_internal_dirs() {
        assert!(is_blocked_path(Path::new("/repo/.git")));
        assert!(is_blocked_path(Path::new("/brain/conv/.system_generated")));
        assert!(is_blocked_path(Path::new("/brain/conv/.user_uploaded")));
        assert!(!is_blocked_path(Path::new("/brain/conv/scratch/target")));
    }
}
