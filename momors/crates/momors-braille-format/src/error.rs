use thiserror::Error;

/// 点字ファイルを読み込めなかった理由。
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum Error {
    /// `%BET` で始まらない（BES / BET のどちらでもない）。
    #[error("not a BES/BET file (missing %BET magic)")]
    NotBetFamily,

    /// `%BET` 系だが、求めた形式と版番号（5 バイト目）が違う。
    #[error("unexpected %BET version: expected '{expected}', found '{found}'")]
    VersionMismatch { expected: char, found: char },

    /// ヘッダが短すぎる、または行幅・行数が読めない。
    #[error("invalid BES/BET header: {0}")]
    InvalidHeader(&'static str),
}

pub type Result<T> = std::result::Result<T, Error>;
