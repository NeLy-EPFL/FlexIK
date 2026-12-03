//! Generates the C++ headers for the Diplomat bridge modules in `src/`
//! (including Diplomat's runtime header) into `include/flexik/`, next to the
//! hand-written umbrella header `include/flexik.hpp`. They're written into the
//! source tree rather than `OUT_DIR` so that C++ builds have a fixed include
//! path.

use std::path::Path;

fn main() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let generated_dir = manifest_dir.join("include/flexik");
    // Start from scratch so headers of removed types don't linger.
    if generated_dir.exists() {
        std::fs::remove_dir_all(&generated_dir).unwrap();
    }

    let mut config = diplomat_tool::config::Config::default();
    // Puts every type in namespace `flexik`, including Diplomat's runtime
    // types (as `flexik::diplomat`), so they can't clash with another
    // Diplomat-generated library.
    config.shared_config.lib_name = Some("flexik".to_string());
    let entry = manifest_dir.join("src/lib.rs");
    let docs_urls = Default::default();
    diplomat_tool::r#gen(&entry, "cpp", &generated_dir, &docs_urls, config, true).unwrap();

    // Not `include/flexik`: this script rewrites it, so cargo would rerun it on
    // every build. If you delete the generated headers but keep `target/`,
    // run `cargo clean -p flexik-cpp` to regenerate them.
    println!("cargo:rerun-if-changed=src");
}
