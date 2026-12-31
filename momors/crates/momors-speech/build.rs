//! feature `koyori` のときだけ、Koyori-TTS Nano の C++ を取り込んでビルドする。取得したソースは変えない。

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    #[cfg(feature = "koyori")]
    koyori();
}

#[cfg(feature = "koyori")]
fn koyori() {
    use std::{env, path::PathBuf};

    println!("cargo:rerun-if-env-changed=KOYORI_NANO_DIR");
    println!("cargo:rerun-if-changed=native");
    let here = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let root = env::var_os("KOYORI_NANO_DIR")
        .map_or_else(|| here.join("vendor/koyori-nano"), PathBuf::from);
    let src = root.join("src");
    assert!(
        src.join("koyori.cpp").is_file(),
        "Koyori-TTS Nano のソースが {} にありません。`task speech:fetch` で取得するか、\
         環境変数 KOYORI_NANO_DIR で場所を指定してください",
        root.display()
    );
    println!("cargo:rerun-if-changed={}", src.display());
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .flag_if_supported("/utf-8")
        .flag_if_supported("/EHsc")
        .warnings(false)
        .include(&src)
        .file("native/koyori_voice.cpp")
        .file("native/koyori_text.cpp")
        .compile("koyori_nano");
}
