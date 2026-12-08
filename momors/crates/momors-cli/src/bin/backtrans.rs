//! `momo-backtrans` — 日本語点字（Unicode 点字）をかなへ逆変換する。
//!
//! 標準入力を 1 行ずつ読み、[`BrailleBackTranslator`] で逆変換して標準出力に 1 行ずつ書く。
//! 数符・外字符・保留中の前置セルは行ごとに行頭から始まる（順変換 `momo --braille` が
//! 行単位なのと揃える）。

use std::io::{self, BufRead, Write};
use std::path::Path;
use std::process::ExitCode;

use clap::{Parser, ValueEnum};
use momors_braille::{BackTransUnknownCharPolicy, BrailleBackTranslator};

/// 日本語点字（Unicode 点字）をかなに逆変換する。
#[derive(Debug, Parser)]
#[command(name = "momo-backtrans", version)]
struct Cli {
    /// 点字テーブル。埋め込みの日本語テーブル名（japanese_grade1 / japanese_no_conversion）か、
    /// 日本語スキーマの .toml のパス
    #[arg(long, default_value = "japanese_grade1")]
    table: String,

    /// 逆引きできない文字（点字以外の文字・テーブルに無いセル）の扱い
    /// （drop: 出力しない／pass-through: そのまま出す）
    #[arg(long, default_value = "drop")]
    unknown_char: UnknownCharArg,
}

/// `--unknown-char` の選択肢。
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum UnknownCharArg {
    Drop,
    PassThrough,
}

impl From<UnknownCharArg> for BackTransUnknownCharPolicy {
    fn from(a: UnknownCharArg) -> Self {
        match a {
            UnknownCharArg::Drop => BackTransUnknownCharPolicy::Drop,
            UnknownCharArg::PassThrough => BackTransUnknownCharPolicy::PassThrough,
        }
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();

    let back = match load_back_translator(&cli.table) {
        Ok(b) => b.with_unknown_char_policy(cli.unknown_char.into()),
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::FAILURE;
        }
    };

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();

    // 1行だけ不正 (例: 不正な UTF-8 バイト列) でも、それ以降の正常な行の
    // 処理を継続する。ストリーム全体を打ち切らず、その行だけ警告してスキップする。
    let mut had_error = false;

    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(e) => {
                eprintln!("入力エラー: {e}");
                had_error = true;
                continue;
            }
        };
        writeln!(out, "{}", back.back_translate(&line)).ok();
    }

    if had_error {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

/// `--table` から逆変換器を作る。存在するファイルならそれを、そうでなければ埋め込みテーブル名として引く。
fn load_back_translator(spec: &str) -> Result<BrailleBackTranslator, String> {
    if Path::new(spec).exists() {
        return BrailleBackTranslator::from_file(spec)
            .map_err(|e| format!("点字テーブル読み込みエラー: {spec}: {e}"));
    }
    if let Some(table) = momors_braille::embedded_table(spec) {
        return Ok(BrailleBackTranslator::new(table));
    }
    let names: Vec<&str> = momors_braille::embedded_tables()
        .iter()
        .filter_map(|t| t.name.as_deref())
        .collect();
    Err(format!(
        "点字テーブル \"{spec}\" が見つかりません。\
         ファイルパスか、埋め込みテーブル名 ({}) を指定してください",
        names.join(" / ")
    ))
}
