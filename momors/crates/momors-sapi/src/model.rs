//! momo のモデルを探して読み込む。

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use momors_core::{Predictor, PredictorConfig};
use momors_speech::accent;
use windows::Win32::Foundation::E_FAIL;
use windows_core::{Error, Result};

use crate::engine::lock;
use crate::register::module_path;

/// 使うモデル（medium）。
pub const DEFAULT: &str = momors_core::MEDIUM_MODEL_FILE;
/// アクセントのモデル。
pub const ACCENT: &str = "accent_basic.mba";

/// モデル `name` の候補を、優先する順に返す。`name` が絶対パスなら、そのファイルだけ。
///
/// `momo` コマンドと同じく環境変数 `MOMO_DATASET_DIR` を先に見る。次に、インストーラで入れたときの場所
/// （この DLL から見た `..\data`）、最後にインストール済みの MOMO を見る。
pub fn candidates(name: &str) -> Vec<PathBuf> {
    let dataset = std::env::var_os("MOMO_DATASET_DIR").map(PathBuf::from);
    let beside = module_path()
        .ok()
        .and_then(|dll| Some(dll.parent()?.parent()?.join("data")));
    let program_files = ["ProgramW6432", "ProgramFiles"]
        .into_iter()
        .filter_map(std::env::var_os)
        .map(|dir| Path::new(&dir).join(r"Momo\data"));
    let path = std::env::var_os("PATH").unwrap_or_default();
    let on_path = std::env::split_paths(&path)
        .filter(|dir| dir.join("momo.exe").is_file())
        .filter_map(|dir| dir.parent().map(|root| root.join("data")));
    in_dirs(
        name,
        dataset
            .into_iter()
            .chain(beside)
            .chain(program_files)
            .chain(on_path),
    )
}

fn in_dirs(name: &str, dirs: impl Iterator<Item = PathBuf>) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for file in dirs.map(|dir| dir.join(name)).filter(|f| f.is_file()) {
        if !out.contains(&file) {
            out.push(file);
        }
    }
    out
}

/// 候補を順に試し、最初に読み込めたものを返す。書きかけや形式の違うモデルがあっても、声が
/// 出なくならないようにする。
pub fn load(candidates: &[PathBuf]) -> Result<Arc<Predictor>> {
    let mut failure = Error::new(E_FAIL, "MOMO のモデルが見つかりません");
    for path in candidates {
        match load_file(path) {
            Ok(predictor) => return Ok(predictor),
            Err(e) => failure = e,
        }
    }
    Err(failure)
}

/// モデルは大きいので、同じプロセスの中では使い回す。
fn load_file(path: &Path) -> Result<Arc<Predictor>> {
    static LOADED: Mutex<Option<(PathBuf, Arc<Predictor>)>> = Mutex::new(None);
    let mut loaded = lock(&LOADED);
    if let Some((at, predictor)) = &*loaded
        && at == path
    {
        return Ok(predictor.clone());
    }
    let predictor = Predictor::load(PredictorConfig::new(path))
        .map_err(|e| Error::new(E_FAIL, format!("{}: {e}", path.display())))?;
    let predictor = Arc::new(predictor);
    *loaded = Some((path.to_path_buf(), predictor.clone()));
    Ok(predictor)
}

/// アクセントのモデル。無いか読めなければ `None` で、Koyori-TTS Nano の推定で話す。
pub fn load_accent(candidates: &[PathBuf]) -> Option<Arc<accent::Model>> {
    static LOADED: Mutex<Option<(PathBuf, Arc<accent::Model>)>> = Mutex::new(None);
    let mut loaded = lock(&LOADED);
    candidates.iter().find_map(|path| {
        if let Some((at, model)) = &*loaded
            && at == path
        {
            return Some(model.clone());
        }
        let model = Arc::new(accent::Model::load(path).ok()?);
        *loaded = Some((path.clone(), model.clone()));
        Some(model)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_accent_model_is_optional() {
        assert!(load_accent(&[]).is_none());
        let broken = std::env::temp_dir().join(format!("momors-sapi-{}.mba", std::process::id()));
        std::fs::write(&broken, b"broken").unwrap();
        assert!(load_accent(std::slice::from_ref(&broken)).is_none());
        // 壊れたものの次に読めるものがあれば、それを使う。モデルが無い環境では確かめられない。
        for good in candidates(ACCENT) {
            assert!(load_accent(&[broken.clone(), good]).is_some());
        }
        std::fs::remove_file(&broken).unwrap();
    }

    #[test]
    fn a_broken_model_is_passed_over() {
        let root = std::env::temp_dir().join(format!("momors-sapi-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let broken = root.join(DEFAULT);
        std::fs::write(&broken, b"broken").unwrap();
        let good = candidates(DEFAULT);
        assert!(!good.is_empty(), "MOMO のモデルが要る");

        let dirs = [root.clone(), root.join("none"), root.clone()];
        let found = in_dirs(DEFAULT, dirs.into_iter());
        assert_eq!(found, std::slice::from_ref(&broken));
        assert!(load(&found).is_err());
        assert!(load(&[found, good].concat()).is_ok());
        // 絶対パスなら、どのフォルダーから探しても同じファイルになる。
        let absolute = broken.to_str().unwrap();
        assert_eq!(
            in_dirs(absolute, [PathBuf::from("x")].into_iter()),
            [broken]
        );
        std::fs::remove_dir_all(&root).unwrap();
    }
}
