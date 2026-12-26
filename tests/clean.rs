use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    time::SystemTime,
};

struct Fixture(PathBuf);
static NEXT_FIXTURE: AtomicU64 = AtomicU64::new(0);

impl Fixture {
    fn new() -> Self {
        let stamp = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "offcut cli {}-{stamp}-{}",
            std::process::id(),
            NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root).unwrap();
        let init = Command::new("git").arg("init").arg(&root).output().unwrap();
        assert!(
            init.status.success(),
            "git init failed: {}",
            String::from_utf8_lossy(&init.stderr)
        );
        fs::write(root.join(".gitignore"), "node_modules/\ndist/\n").unwrap();
        for name in ["node_modules", "dist", "target", "local-state"] {
            fs::create_dir_all(root.join(name)).unwrap();
            fs::write(root.join(name).join("data"), "test").unwrap();
        }
        Self(root)
    }

    fn clean(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_offcut"))
            .arg("--root")
            .arg(&self.0)
            .arg("clean")
            .args(args)
            .stdin(Stdio::null())
            .output()
            .unwrap()
    }

    fn assert_untouched(&self) {
        for name in ["node_modules", "dist", "target", "local-state"] {
            assert_eq!(
                fs::read_to_string(self.0.join(name).join("data")).unwrap(),
                "test"
            );
        }
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn assert_success(output: &Output) -> String {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout.clone()).unwrap()
}

fn on_disk_file_bytes(path: &Path) -> u64 {
    let meta = fs::symlink_metadata(path).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        meta.blocks().saturating_mul(512)
    }
    #[cfg(not(unix))]
    {
        meta.len()
    }
}

#[test]
fn dry_run_previews_without_deleting_even_with_yes() {
    let fixture = Fixture::new();
    let output = fixture.clean(&["--older-than", "0", "--min-size", "0", "--dry-run", "--yes"]);
    let stdout = assert_success(&output);
    assert!(stdout.contains("Plan: delete 2 artifact dirs from 1 repos"));
    assert!(stdout.contains("[dry-run]"));
    assert!(stdout.contains("Nothing deleted"));
    fixture.assert_untouched();
}

#[test]
fn yes_deletes_only_ignored_artifacts() {
    let fixture = Fixture::new();
    let output = fixture.clean(&[
        "--older-than",
        "0",
        "--min-size",
        "0",
        "--yes",
        "--threads",
        "2",
    ]);
    assert!(assert_success(&output).contains("Deleted: 2 dirs"));
    assert!(!fixture.0.join("node_modules").exists());
    assert!(!fixture.0.join("dist").exists());
    assert!(fixture.0.join("target/data").is_file());
    assert!(fixture.0.join("local-state/data").is_file());
    assert!(fixture.0.join(".gitignore").is_file());
    assert!(fixture.0.join(".git").is_dir());
}

#[test]
fn noninteractive_cleanup_requires_explicit_yes() {
    let fixture = Fixture::new();
    let output = fixture.clean(&["--older-than", "0", "--min-size", "0"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("use --yes"));
    fixture.assert_untouched();
}

#[test]
fn age_and_repo_total_size_filters_limit_cleanup() {
    let fixture = Fixture::new();
    let combined_bytes = on_disk_file_bytes(&fixture.0.join("node_modules/data"))
        + on_disk_file_bytes(&fixture.0.join("dist/data"));
    let too_large = format!("{}B", combined_bytes + 1);
    let exact_fit = format!("{combined_bytes}B");

    for args in [
        vec!["--yes"],
        vec!["--min-size", "0", "--yes"],
        vec!["--older-than", "0", "--min-size", &too_large, "--yes"],
    ] {
        assert!(assert_success(&fixture.clean(&args)).contains("Nothing to clean"));
        fixture.assert_untouched();
    }
    assert!(
        assert_success(&fixture.clean(&["--older-than", "0", "--min-size", &exact_fit, "--yes"]))
            .contains("Deleted: 2 dirs")
    );
}

#[test]
fn custom_artifact_list_is_respected() {
    let fixture = Fixture::new();
    let output = fixture.clean(&[
        "--no-default-artifacts",
        "--artifact",
        "dist",
        "--older-than",
        "0",
        "--min-size",
        "0",
        "-y",
    ]);
    assert!(assert_success(&output).contains("Deleted: 1 dirs"));
    assert!(!fixture.0.join("dist").exists());
    assert!(fixture.0.join("node_modules/data").is_file());
}

#[test]
fn clean_refuses_ignored_dir_containing_force_tracked_file() {
    let fixture = Fixture::new();
    // Force-track a file inside gitignored `dist/`.
    assert!(
        Command::new("git")
            .arg("-C")
            .arg(&fixture.0)
            .args(["add", "-f", "dist/data"])
            .output()
            .unwrap()
            .status
            .success()
    );

    let output = fixture.clean(&["--older-than", "0", "--min-size", "0", "--yes"]);
    let stdout = assert_success(&output);
    assert!(stdout.contains("Deleted: 1 dirs"));
    assert!(!fixture.0.join("node_modules").exists());
    assert!(
        fixture.0.join("dist/data").is_file(),
        "force-tracked file inside ignored dir must never be deleted"
    );
}

#[test]
fn clean_json_dry_run_outputs_pure_valid_json() {
    let fixture = Fixture::new();
    let output = fixture.clean(&[
        "--older-than",
        "0",
        "--min-size",
        "0",
        "--dry-run",
        "--json",
    ]);
    let stdout = assert_success(&output);
    let parsed: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(parsed["dry_run"], true);
    assert_eq!(parsed["planned_dirs"], 2);
    assert_eq!(parsed["deleted_dirs"], 0);
    assert_eq!(parsed["scan"]["total_repos"], 1);
    fixture.assert_untouched();
}

#[test]
fn gemini_brain_scratch_clean_deletes_only_verified_caches() {
    let stamp = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let gemini_home = std::env::temp_dir().join(format!(
        "offcut-clean-brain-{}-{stamp}-{}",
        std::process::id(),
        NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed)
    ));
    let conv = gemini_home.join("antigravity-cli/brain/conv-1");
    let scratch = conv.join("scratch");
    let cargo_tag = "Signature: 8a477f597d28d172789f06886806bc55\n# This file is a cache directory tag created by cargo.\n";

    // Cleanable: git repo clone, standalone cargo target, non-git rust/node projects.
    let git_repo = scratch.join("cloned");
    fs::create_dir_all(git_repo.join("target")).unwrap();
    assert!(
        Command::new("git")
            .arg("init")
            .arg(&git_repo)
            .output()
            .unwrap()
            .status
            .success()
    );
    fs::write(git_repo.join(".gitignore"), "target/\n").unwrap();
    fs::write(git_repo.join("target/out"), "bin").unwrap();

    let cargo_android = scratch.join("cargo-android");
    fs::create_dir_all(cargo_android.join("debug")).unwrap();
    fs::write(cargo_android.join("CACHEDIR.TAG"), cargo_tag).unwrap();
    fs::write(cargo_android.join("debug/lib"), "x").unwrap();

    let rust_proj = scratch.join("downstream-rust/rust");
    fs::create_dir_all(rust_proj.join("target")).unwrap();
    fs::write(rust_proj.join("Cargo.toml"), "[package]\n").unwrap();
    fs::write(rust_proj.join("target/a"), "x").unwrap();

    let node_proj = scratch.join("rp-check");
    fs::create_dir_all(node_proj.join("node_modules")).unwrap();
    fs::create_dir_all(node_proj.join("build")).unwrap();
    fs::write(node_proj.join("package.json"), "{}\n").unwrap();
    fs::write(node_proj.join("node_modules/a"), "x").unwrap();
    fs::write(node_proj.join("build/keep"), "x").unwrap();

    // Must remain completely untouched.
    fs::create_dir_all(scratch.join("random/target")).unwrap();
    fs::write(scratch.join("random/target/keep"), "x").unwrap();
    fs::create_dir_all(scratch.join("scripts")).unwrap();
    fs::write(scratch.join("scripts/run.sh"), "echo ok\n").unwrap();
    fs::write(scratch.join("notes.md"), "keep").unwrap();
    fs::write(scratch.join("data.json"), "{}").unwrap();
    fs::create_dir_all(scratch.join("non-cargo-cache/debug")).unwrap();
    fs::write(
        scratch.join("non-cargo-cache/CACHEDIR.TAG"),
        "Signature: 8a477f597d28d172789f06886806bc55\n",
    )
    .unwrap();
    fs::create_dir_all(conv.join(".system_generated/proj/target")).unwrap();
    fs::write(
        conv.join(".system_generated/proj/Cargo.toml"),
        "[package]\n",
    )
    .unwrap();
    fs::create_dir_all(conv.join(".user_uploaded/proj/node_modules")).unwrap();
    fs::write(conv.join(".user_uploaded/proj/package.json"), "{}\n").unwrap();
    fs::write(conv.join("walkthrough.md"), "# keep").unwrap();
    fs::create_dir_all(gemini_home.join("antigravity-cli/conversations/proj/target")).unwrap();
    fs::write(
        gemini_home.join("antigravity-cli/conversations/proj/Cargo.toml"),
        "[package]\n",
    )
    .unwrap();

    let dry = Command::new(env!("CARGO_BIN_EXE_offcut"))
        .env("GEMINI_CLI_HOME", &gemini_home)
        .args([
            "--source",
            "gemini",
            "clean",
            "--older-than",
            "0",
            "--min-size",
            "0",
            "--dry-run",
            "--json",
        ])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let dry_json: serde_json::Value = serde_json::from_str(&assert_success(&dry)).unwrap();
    assert_eq!(dry_json["dry_run"], true);
    assert_eq!(dry_json["planned_dirs"], 4);
    assert_eq!(dry_json["deleted_dirs"], 0);

    let real = Command::new(env!("CARGO_BIN_EXE_offcut"))
        .env("GEMINI_CLI_HOME", &gemini_home)
        .args([
            "--source",
            "gemini",
            "clean",
            "--older-than",
            "0",
            "--min-size",
            "0",
            "--yes",
        ])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let real_stdout = assert_success(&real);
    assert!(real_stdout.contains("Deleted: 4 dirs"), "{real_stdout}");

    assert!(!git_repo.join("target").exists());
    assert!(!cargo_android.exists());
    assert!(!rust_proj.join("target").exists());
    assert!(rust_proj.join("Cargo.toml").is_file());
    assert!(!node_proj.join("node_modules").exists());
    assert!(node_proj.join("package.json").is_file());
    assert!(node_proj.join("build/keep").is_file());
    assert!(scratch.join("random/target/keep").is_file());
    assert!(scratch.join("scripts/run.sh").is_file());
    assert!(scratch.join("notes.md").is_file());
    assert!(scratch.join("data.json").is_file());
    assert!(scratch.join("non-cargo-cache/debug").is_dir());
    assert!(conv.join(".system_generated/proj/target").is_dir());
    assert!(conv.join(".user_uploaded/proj/node_modules").is_dir());
    assert!(conv.join("walkthrough.md").is_file());
    assert!(
        gemini_home
            .join("antigravity-cli/conversations/proj/target")
            .is_dir()
    );

    let _ = fs::remove_dir_all(&gemini_home);
}

#[cfg(unix)]
#[test]
fn older_than_zero_includes_recent_write_but_skips_live_cargo_lock() {
    use std::os::unix::io::AsRawFd;

    let stamp = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = std::env::temp_dir().join(format!(
        "offcut-recent-vs-lock-{}-{stamp}-{}",
        std::process::id(),
        NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed)
    ));
    let recent_repo = root.join("repo-recent");
    let locked_repo = root.join("repo-locked");

    for repo in [&recent_repo, &locked_repo] {
        fs::create_dir_all(repo.join("target/debug")).unwrap();
        assert!(
            Command::new("git")
                .arg("init")
                .arg(repo)
                .output()
                .unwrap()
                .status
                .success()
        );
        fs::write(repo.join(".gitignore"), "target/\n").unwrap();
        fs::write(repo.join("target/debug/bin"), "x").unwrap();
    }

    let lock_path = locked_repo.join("target/debug/.cargo-lock");
    fs::write(&lock_path, "").unwrap();
    let lock_file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&lock_path)
        .unwrap();
    assert_eq!(
        unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) },
        0
    );

    // `--older-than 0` includes `recent_write` but skips live `cargo_lock`.
    let dry_json = Command::new(env!("CARGO_BIN_EXE_offcut"))
        .arg("--root")
        .arg(&root)
        .args([
            "clean",
            "--older-than",
            "0",
            "--min-size",
            "0",
            "--dry-run",
            "--json",
        ])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&assert_success(&dry_json)).unwrap();
    assert_eq!(parsed["planned_dirs"], 1);
    assert!(
        parsed["scan"]["repos"][0]["repo_root"]
            .as_str()
            .unwrap()
            .ends_with("repo-recent")
    );
    assert!(
        parsed["scan"]["repos"][0]["active_reasons"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "recent_write")
    );

    // Human-readable output reports both the skipped live-active workspace and the recent_write note.
    let dry_text = Command::new(env!("CARGO_BIN_EXE_offcut"))
        .arg("--root")
        .arg(&root)
        .args(["clean", "--older-than", "0", "--min-size", "0", "--dry-run"])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let _ = assert_success(&dry_text);
    let stderr = String::from_utf8_lossy(&dry_text.stderr);
    assert!(stderr.contains("skipped 1 active workspace(s)"), "{stderr}");
    assert!(
        stderr.contains("--older-than 0 disables age/recent_write filtering"),
        "{stderr}"
    );

    // `--include-active` includes the locked repo as well.
    let inc = Command::new(env!("CARGO_BIN_EXE_offcut"))
        .arg("--root")
        .arg(&root)
        .args([
            "clean",
            "--older-than",
            "0",
            "--min-size",
            "0",
            "--dry-run",
            "--include-active",
            "--json",
        ])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let inc_parsed: serde_json::Value = serde_json::from_str(&assert_success(&inc)).unwrap();
    assert_eq!(inc_parsed["planned_dirs"], 2);

    // `--older-than 1` skips the recent_write repo as well.
    let older1 = Command::new(env!("CARGO_BIN_EXE_offcut"))
        .arg("--root")
        .arg(&root)
        .args([
            "clean",
            "--older-than",
            "1",
            "--min-size",
            "0",
            "--dry-run",
            "--json",
        ])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let older1_parsed: serde_json::Value = serde_json::from_str(&assert_success(&older1)).unwrap();
    assert_eq!(older1_parsed["planned_dirs"], 0);

    drop(lock_file);
    let _ = fs::remove_dir_all(&root);
}
