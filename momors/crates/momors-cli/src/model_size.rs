//! 読みモデルの選択肢（`momo` と `momo-inspect` で共通）。

use clap::ValueEnum;

/// モデルサイズの選択肢
///
/// - medium: large の読みの重みを枝刈りした小さい版
/// - large: w7（標準）
#[derive(Debug, Clone, PartialEq, ValueEnum)]
pub enum ModelSize {
    Medium,
    Large,
}

impl ModelSize {
    /// `--model` の値を読む。0.15 まであった small には、代わりのモデルを案内する。
    pub fn parse(name: &str) -> Result<Self, String> {
        if name == "small" {
            return Err(
                "small は 0.16.0 で廃止しました。より小さく正確な medium を使ってください"
                    .to_string(),
            );
        }
        Self::from_str(name, false).map_err(|_| "medium か large を指定してください".to_string())
    }

    pub fn file_path(&self) -> &'static str {
        match self {
            ModelSize::Medium => momors_core::MEDIUM_MODEL_FILE,
            ModelSize::Large => momors_core::LARGE_MODEL_FILE,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_names() {
        assert_eq!(ModelSize::parse("medium"), Ok(ModelSize::Medium));
        assert_eq!(ModelSize::parse("large"), Ok(ModelSize::Large));
        assert!(ModelSize::parse("small").unwrap_err().contains("medium"));
        assert!(ModelSize::parse("huge").is_err());
    }
}
