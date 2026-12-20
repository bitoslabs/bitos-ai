//! Bundle the split UI assets (`src/ui/css`, `src/ui/js`) into the single
//! self-contained HTML document served at `GET /`.
//!
//! Keeping sources split by responsibility makes them easy to maintain, while
//! the generated page still needs only one request and works under the strict
//! inline-only Content Security Policy in `src/ui.rs`.

use std::env;
use std::error::Error;
use std::fs;
use std::path::Path;

const TEMPLATE: &str = "src/ui/index.html";
const MANIFEST: &str = "src/ui/bundle.manifest";
const STYLES_MARKER: &str = "/*__STYLES__*/";
const SCRIPTS_MARKER: &str = "/*__SCRIPTS__*/";
const OUTPUT_FILE: &str = "chat_ui.html";

fn read(manifest_dir: &Path, relative: &str) -> Result<String, Box<dyn Error>> {
    let path = manifest_dir.join(relative);
    println!("cargo:rerun-if-changed={relative}");
    fs::read_to_string(&path).map_err(|err| format!("failed to read {relative}: {err}").into())
}

fn main() -> Result<(), Box<dyn Error>> {
    let manifest_dir = env::var("CARGO_MANIFEST_DIR")?;
    let manifest_dir = Path::new(&manifest_dir);
    let out_dir = env::var("OUT_DIR")?;

    let template = read(manifest_dir, TEMPLATE)?;
    let manifest = read(manifest_dir, MANIFEST)?;

    if !template.contains(STYLES_MARKER) || !template.contains(SCRIPTS_MARKER) {
        return Err(format!("{TEMPLATE} must contain {STYLES_MARKER} and {SCRIPTS_MARKER}").into());
    }

    let mut styles = String::new();
    let mut scripts = String::new();

    for raw_line in manifest.lines() {
        let entry = raw_line.trim();
        if entry.is_empty() || entry.starts_with('#') {
            continue;
        }
        let source = read(manifest_dir, &format!("src/ui/{entry}"))?;
        match Path::new(entry).extension().and_then(|ext| ext.to_str()) {
            Some(ext) if ext.eq_ignore_ascii_case("css") => {
                styles.push_str(source.trim_end());
                styles.push('\n');
            }
            Some(ext) if ext.eq_ignore_ascii_case("js") => {
                scripts.push_str(source.trim_end());
                scripts.push('\n');
            }
            _ => {
                return Err(format!("unsupported UI asset type in {MANIFEST}: {entry}").into());
            }
        }
    }

    let html = template
        .replacen(STYLES_MARKER, &styles, 1)
        .replacen(SCRIPTS_MARKER, &scripts, 1);

    fs::write(Path::new(&out_dir).join(OUTPUT_FILE), html)?;
    Ok(())
}
