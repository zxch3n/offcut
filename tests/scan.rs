use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

static NEXT_SCAN_FIXTURE: AtomicU64 = AtomicU64::new(0);

fn make_temp_dir(prefix: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "{prefix}-{}-{stamp}-{}",
        std::process::id(),
        NEXT_SCAN_FIXTURE.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&path).unwrap();
    path
}

#[test]
fn scan_silently_skips_broken_worktrees() {
    let root = make_temp_dir("offcut-broken-worktree");
    let broken = root.join("broken");
    let healthy = root.join("healthy");
    fs::create_dir_all(broken.join("node_modules")).unwrap();
    fs::write(broken.join(".git"), "gitdir: ../missing/worktrees/broken\n").unwrap();
    fs::create_dir_all(healthy.join("node_modules")).unwrap();
    let init = Command::new("git")
        .arg("init")
        .arg(&healthy)
        .output()
        .unwrap();
    assert!(init.status.success());
    fs::write(healthy.join(".gitignore"), "node_modules/\n").unwrap();
    fs::write(healthy.join("node_modules/artifact"), "test").unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_offcut"))
        .arg("--root")
        .arg(&root)
        .arg("scan")
        .output()
        .unwrap();

    assert!(output.status.success());
    assert!(
        output.stderr.is_empty(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("Repos with gitignored artifacts: 1"));
    assert!(stdout.contains("healthy"));
    assert!(broken.join("node_modules").is_dir());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn scan_json_finds_multiple_roots_target_prefix_and_nested_artifacts_inside_tracked_build() {
    let root_a = make_temp_dir("offcut-multi-a");
    let root_b = make_temp_dir("offcut-multi-b");

    // Repo A has a tracked `build/` folder containing an ignored `build/tools/node_modules`,
    // plus an ignored `target-e2e/` matching the `target-*` prefix pattern.
    let repo_a = root_a.join("repo-a");
    fs::create_dir_all(repo_a.join("build/tools/node_modules")).unwrap();
    fs::create_dir_all(repo_a.join("target-e2e")).unwrap();
    assert!(
        Command::new("git")
            .arg("init")
            .arg(&repo_a)
            .output()
            .unwrap()
            .status
            .success()
    );
    fs::write(repo_a.join(".gitignore"), "node_modules/\ntarget-*/\n").unwrap();
    fs::write(repo_a.join("build/README.md"), "tracked build scripts").unwrap();
    fs::write(repo_a.join("build/tools/node_modules/pkg.js"), "ignored").unwrap();
    fs::write(repo_a.join("target-e2e/bin"), "ignored").unwrap();

    // Repo B has `.zig-cache/` ignored.
    let repo_b = root_b.join("repo-b");
    fs::create_dir_all(repo_b.join(".zig-cache")).unwrap();
    assert!(
        Command::new("git")
            .arg("init")
            .arg(&repo_b)
            .output()
            .unwrap()
            .status
            .success()
    );
    fs::write(repo_b.join(".gitignore"), ".zig-cache/\n").unwrap();
    fs::write(repo_b.join(".zig-cache/obj"), "zig").unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_offcut"))
        .arg("--root")
        .arg(&root_a)
        .arg("--root")
        .arg(&root_b)
        .args(["scan", "--json"])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(parsed["total_repos"], 2);
    assert_eq!(parsed["total_artifacts"], 3);

    let all_rel_paths: Vec<String> = parsed["repos"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|repo| repo["artifacts"].as_array().unwrap())
        .map(|a| a["relative_path"].as_str().unwrap().to_string())
        .collect();
    assert!(all_rel_paths.contains(&"build/tools/node_modules".to_string()));
    assert!(all_rel_paths.contains(&"target-e2e".to_string()));
    assert!(all_rel_paths.contains(&".zig-cache".to_string()));

    let _ = fs::remove_dir_all(root_a);
    let _ = fs::remove_dir_all(root_b);
}

#[test]
fn roots_subcommand_outputs_valid_json() {
    let root = make_temp_dir("offcut-roots-cmd");
    let output = Command::new(env!("CARGO_BIN_EXE_offcut"))
        .arg("--root")
        .arg(&root)
        .args(["roots", "--json"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let parsed: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("roots --json must be valid JSON");
    assert_eq!(parsed["roots"].as_array().unwrap().len(), 1);
    let _ = fs::remove_dir_all(root);
}

fn init_git_repo_with_ignored(repo: &std::path::Path, gitignore: &str) {
    fs::create_dir_all(repo).unwrap();
    assert!(
        Command::new("git")
            .arg("init")
            .arg(repo)
            .output()
            .unwrap()
            .status
            .success()
    );
    fs::write(repo.join(".gitignore"), gitignore).unwrap();
}

#[test]
fn gemini_brain_scratch_discovers_git_and_nongit_caches_safely() {
    let gemini_home = make_temp_dir("offcut-gemini-home");
    let cli_conv = gemini_home.join("antigravity-cli/brain/conv-cli");
    let cli_scratch = cli_conv.join("scratch");
    let acp_scratch = gemini_home.join("antigravity-acp/brain/conv-acp/scratch");
    let app_scratch = gemini_home.join("antigravity/brain/conv-app/scratch");
    fs::create_dir_all(&cli_scratch).unwrap();
    fs::create_dir_all(&acp_scratch).unwrap();
    fs::create_dir_all(&app_scratch).unwrap();

    // 1. Git repo clone in scratch.
    let git_repo = cli_scratch.join("cloned-repo");
    init_git_repo_with_ignored(&git_repo, "target/\n");
    fs::create_dir_all(git_repo.join("target")).unwrap();
    fs::write(git_repo.join("target/bin"), "x").unwrap();

    // 2. Standalone CARGO_TARGET_DIRs.
    let cargo_tag = "Signature: 8a477f597d28d172789f06886806bc55\n# This file is a cache directory tag created by cargo.\n";
    let cargo_android = cli_scratch.join("cargo-android");
    fs::create_dir_all(cargo_android.join("debug")).unwrap();
    fs::write(cargo_android.join("CACHEDIR.TAG"), cargo_tag).unwrap();
    let target_za = acp_scratch.join("target-za");
    fs::create_dir_all(&target_za).unwrap();
    fs::write(target_za.join("CACHEDIR.TAG"), cargo_tag).unwrap();
    fs::write(target_za.join(".rustc_info.json"), "{}").unwrap();

    // 3. Non-git project artifacts.
    let rust_proj = cli_scratch.join("downstream-rust/rust");
    fs::create_dir_all(rust_proj.join("target")).unwrap();
    fs::write(rust_proj.join("Cargo.toml"), "[package]\n").unwrap();
    let node_proj = cli_scratch.join("rp-check");
    fs::create_dir_all(node_proj.join("node_modules")).unwrap();
    fs::create_dir_all(node_proj.join("build")).unwrap();
    fs::write(node_proj.join("package.json"), "{}\n").unwrap();
    let next_proj = app_scratch.join("web-app");
    fs::create_dir_all(next_proj.join(".next")).unwrap();
    fs::write(next_proj.join("next.config.mjs"), "export default {}\n").unwrap();
    let swift_proj = cli_scratch.join("swift-tool");
    fs::create_dir_all(swift_proj.join(".build")).unwrap();
    fs::write(
        swift_proj.join("Package.swift"),
        "// swift-tools-version:5.9\n",
    )
    .unwrap();

    // 4. Forbidden/non-cache files and directories that MUST never be matched.
    fs::create_dir_all(cli_conv.join(".system_generated/proj/target")).unwrap();
    fs::write(
        cli_conv.join(".system_generated/proj/Cargo.toml"),
        "[package]\n",
    )
    .unwrap();
    fs::create_dir_all(cli_conv.join(".system_generated/cargo-fake/debug")).unwrap();
    fs::write(
        cli_conv.join(".system_generated/cargo-fake/CACHEDIR.TAG"),
        cargo_tag,
    )
    .unwrap();
    fs::create_dir_all(cli_conv.join(".user_uploaded/app/node_modules")).unwrap();
    fs::write(cli_conv.join(".user_uploaded/app/package.json"), "{}\n").unwrap();
    fs::write(cli_conv.join("walkthrough.md"), "# artifact\n").unwrap();
    fs::create_dir_all(gemini_home.join("antigravity-cli/conversations/proj/target")).unwrap();
    fs::write(
        gemini_home.join("antigravity-cli/conversations/proj/Cargo.toml"),
        "[package]\n",
    )
    .unwrap();
    fs::create_dir_all(cli_scratch.join("random/target")).unwrap();
    let non_cargo_cache = cli_scratch.join("other-cache");
    fs::create_dir_all(non_cargo_cache.join("debug")).unwrap();
    fs::write(
        non_cargo_cache.join("CACHEDIR.TAG"),
        "Signature: 8a477f597d28d172789f06886806bc55\n",
    )
    .unwrap();
    fs::write(cli_scratch.join("run.sh"), "#!/bin/sh\n").unwrap();
    fs::write(cli_scratch.join("notes.md"), "keep\n").unwrap();
    fs::write(cli_scratch.join("data.json"), "{}\n").unwrap();

    // Verify `roots --json` reports `brain/*/scratch` with `non_git_artifacts: true`.
    let roots_out = Command::new(env!("CARGO_BIN_EXE_offcut"))
        .env("GEMINI_CLI_HOME", &gemini_home)
        .args(["--source", "gemini", "roots", "--json"])
        .output()
        .unwrap();
    assert!(
        roots_out.status.success(),
        "{}",
        String::from_utf8_lossy(&roots_out.stderr)
    );
    let roots_json: serde_json::Value = serde_json::from_slice(&roots_out.stdout).unwrap();
    let root_entries = roots_json["roots"].as_array().unwrap();
    for expected_suffix in [
        "antigravity-cli/brain/*/scratch",
        "antigravity-acp/brain/*/scratch",
        "antigravity/brain/*/scratch",
    ] {
        assert!(
            root_entries.iter().any(|r| {
                r["path"]
                    .as_str()
                    .is_some_and(|p| p.ends_with(expected_suffix))
                    && r["non_git_artifacts"] == true
            }),
            "missing expected root ending with {expected_suffix} in {roots_json}"
        );
    }

    // Verify `scan --json` discovers expected items and skips forbidden/false-positive items.
    let scan_out = Command::new(env!("CARGO_BIN_EXE_offcut"))
        .env("GEMINI_CLI_HOME", &gemini_home)
        .args(["--source", "gemini", "scan", "--json"])
        .output()
        .unwrap();
    assert!(
        scan_out.status.success(),
        "{}",
        String::from_utf8_lossy(&scan_out.stderr)
    );
    let scan_json: serde_json::Value = serde_json::from_slice(&scan_out.stdout).unwrap();
    let repos = scan_json["repos"].as_array().unwrap();
    let found_artifacts: Vec<(String, String, bool)> = repos
        .iter()
        .flat_map(|r| {
            let repo_kind = r["kind"].as_str().unwrap().to_string();
            let has_null_head = r["head"].is_null();
            r["artifacts"].as_array().unwrap().iter().map(move |a| {
                (
                    a["path"].as_str().unwrap().to_string(),
                    repo_kind.clone(),
                    has_null_head,
                )
            })
        })
        .collect();

    assert_eq!(found_artifacts.len(), 7, "found: {found_artifacts:#?}");
    for (suffix, expected_kind, expect_null_head) in [
        ("conv-cli/scratch/cloned-repo/target", "git_repo", true),
        ("conv-cli/scratch/cargo-android", "cargo_target_dir", true),
        ("conv-acp/scratch/target-za", "cargo_target_dir", true),
        (
            "conv-cli/scratch/downstream-rust/rust/target",
            "ephemeral_project",
            true,
        ),
        (
            "conv-cli/scratch/rp-check/node_modules",
            "ephemeral_project",
            true,
        ),
        ("conv-app/scratch/web-app/.next", "ephemeral_project", true),
        (
            "conv-cli/scratch/swift-tool/.build",
            "ephemeral_project",
            true,
        ),
    ] {
        assert!(
            found_artifacts.iter().any(|(path, kind, null_head)| {
                path.ends_with(suffix) && kind == expected_kind && *null_head == expect_null_head
            }),
            "missing ({suffix}, {expected_kind}) in {found_artifacts:#?}"
        );
    }

    // Verify `--exclude` works on a conversation or scratch directory.
    let excl_out = Command::new(env!("CARGO_BIN_EXE_offcut"))
        .env("GEMINI_CLI_HOME", &gemini_home)
        .arg("--exclude")
        .arg(&cli_conv)
        .args(["--source", "gemini", "scan", "--json"])
        .output()
        .unwrap();
    assert!(excl_out.status.success());
    let excl_json: serde_json::Value = serde_json::from_slice(&excl_out.stdout).unwrap();
    assert_eq!(excl_json["total_artifacts"], 2);

    // Verify `--root` and `--cwd-only` NEVER enable non-git cache discovery on ordinary dirs.
    let explicit_out = Command::new(env!("CARGO_BIN_EXE_offcut"))
        .arg("--root")
        .arg(&cli_scratch)
        .args(["scan", "--json"])
        .output()
        .unwrap();
    assert!(explicit_out.status.success());
    let explicit_json: serde_json::Value = serde_json::from_slice(&explicit_out.stdout).unwrap();
    assert_eq!(explicit_json["total_artifacts"], 1);
    assert_eq!(explicit_json["repos"][0]["kind"], "git_repo");

    let cwd_out = Command::new(env!("CARGO_BIN_EXE_offcut"))
        .current_dir(&cli_scratch)
        .args(["--cwd-only", "scan", "--json"])
        .output()
        .unwrap();
    assert!(cwd_out.status.success());
    let cwd_json: serde_json::Value = serde_json::from_slice(&cwd_out.stdout).unwrap();
    assert_eq!(cwd_json["total_artifacts"], 1);
    assert_eq!(cwd_json["repos"][0]["kind"], "git_repo");

    let _ = fs::remove_dir_all(gemini_home);
}
