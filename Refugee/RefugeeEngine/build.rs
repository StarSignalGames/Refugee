//! Makes FFmpeg's DLLs findable at run time.
//!
//! The engine links FFmpeg dynamically, so every program that uses it needs `avcodec-*.dll`
//! and friends, or Windows refuses to start it. The DLLs come from `$FFMPEG_DIR/bin` (set in
//! `.cargo/config.toml`). Two things are arranged:
//!
//! * `cargo run` and `cargo test` get that folder on their library search path, which covers
//!   the game and the test programs, wherever Cargo puts them.
//! * The DLLs are also hard-linked (or copied) next to the built game, in
//!   `target/<profile>/`, so the game starts when launched directly and can be shipped as is.

use std::env;
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=FFMPEG_DIR");

    let Ok(ffmpeg_dir) = env::var("FFMPEG_DIR") else { return };
    let bin = Path::new(&ffmpeg_dir).join("bin");
    let Ok(entries) = fs::read_dir(&bin) else {
        println!("cargo:warning=FFmpeg bin directory not found: {}", bin.display());
        return;
    };
    println!("cargo:rerun-if-changed={}", bin.display());
    println!("cargo:rustc-link-search=native={}", bin.display());

    // The final artifacts directory is the ancestor of OUT_DIR named after the profile
    // (`debug` or `release`), whatever the layout of the target directory.
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR is set by Cargo"));
    let profile = env::var("PROFILE").unwrap_or_else(|_| "debug".into());
    let Some(profile_dir) = out_dir.ancestors().find(|a| a.file_name() == Some(OsStr::new(&profile))) else {
        println!("cargo:warning=could not find the '{profile}' directory above {}", out_dir.display());
        return;
    };

    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("dll") {
            continue;
        }
        let dest = profile_dir.join(entry.file_name());
        let size = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        // Already there and the same size: nothing to do.
        if fs::metadata(&dest).map(|m| m.len() == size).unwrap_or(false) {
            continue;
        }
        let _ = fs::remove_file(&dest);
        if fs::hard_link(&path, &dest).is_err() {
            if let Err(e) = fs::copy(&path, &dest) {
                println!("cargo:warning=could not place {}: {e}", dest.display());
            }
        }
    }
}
