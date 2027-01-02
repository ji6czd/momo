//! 標準のモデルの名前とファイル名。

/// medium（large の読みの重みを枝刈りした小さい版）のファイル名。
pub const MEDIUM_MODEL_FILE: &str = "braille_basic_medium.mbm";
/// large（標準）のファイル名。
pub const LARGE_MODEL_FILE: &str = "braille_basic_large.mbm";

/// モデルの名前（`"medium"` / `"large"`）からファイル名を引く。知らない名前なら `None`。
pub fn model_file_name(name: &str) -> Option<&'static str> {
    match name {
        "medium" => Some(MEDIUM_MODEL_FILE),
        "large" => Some(LARGE_MODEL_FILE),
        _ => None,
    }
}
