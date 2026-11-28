//! 実際の BES / BET ファイル（`momors/testdata/`）を読むテスト。
//! testdata はリポジトリにしかないので、パッケージ（crates.io）には含めない。

use momors_braille_format::{read_bes, read_bet, write_bes};

const SAMPLE_BES: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../testdata/sample.bes"
));
const SAMPLE_BET: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../testdata/sample.BET"
));

#[test]
fn reads_real_sample_bes() {
    let img = read_bes(SAMPLE_BES).unwrap();
    assert_eq!(img.line_width, 32);
    assert_eq!(img.lines_per_page, 22);
    assert!(!img.pages.is_empty());
    assert!(img.pages.iter().all(|p| p.len() <= img.lines_per_page));
}

#[test]
fn reads_real_sample_bet() {
    let img = read_bet(SAMPLE_BET).unwrap();
    assert_eq!(img.line_width, 32);
    assert_eq!(img.lines_per_page, 22);
    assert!(!img.pages.is_empty());
}

#[test]
fn real_sample_bes_survives_rewrite() {
    // 読んだ印刷イメージを書き直して読み戻しても、同じ印刷イメージになる。
    let img = read_bes(SAMPLE_BES).unwrap();
    assert_eq!(read_bes(&write_bes(&img)).unwrap(), img);
}
