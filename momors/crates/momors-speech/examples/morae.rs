//! 読み上げる拍の並びを書き出す（アクセントのモデルの学習と評価のため）。
//!
//! 推論と同じ [`pronounce`] を通すので、数字や記号の読みが学習と推論でそろう。
//!
//! 標準入力は1行1文で `原文 TAB 仮名 TAB 位置,位置,…`（位置は仮名の1文字ごとの、原文の文字位置）。
//! 引数に momo のモデル（.mbm）を渡すと、1行に原文だけを書き、仮名は momo が推定する。
//! 標準出力は1行1文の JSON で、句ごとに `[[拍,…],[原文の位置,…],後の区切り]`。
//!
//! さらにアクセントのモデル（.mba）を渡すと、句に拍ごとの点数 `[[下がる,切れ目],…]` を足す
//! （Python の計算と同じになるかを確かめるため）。

use std::error::Error;
use std::io::{self, BufRead, BufWriter, Write};

use momors_core::{Predictor, PredictorConfig};
use momors_speech::accent::Model;
use momors_speech::koyori::spell_out;
use momors_speech::{Speech, Utterance, mora, pronounce, read};

fn main() -> Result<(), Box<dyn Error>> {
    let predictor = std::env::args_os()
        .nth(1)
        .map(|model| Predictor::load(PredictorConfig::new(model)))
        .transpose()?;
    let accent = std::env::args_os().nth(2).map(Model::load).transpose()?;
    let mut out = BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line?;
        let mut speech = match &predictor {
            Some(predictor) => read(predictor, &line)?,
            None => annotated(&line)?,
        };
        speech.utterances.iter_mut().for_each(spell_out);
        let phrases: Vec<String> = speech
            .utterances
            .iter()
            .flat_map(|u| phrases(u, accent.as_ref()))
            .collect();
        writeln!(out, "[{}]", phrases.join(","))?;
    }
    out.flush()?;
    Ok(())
}

fn annotated(line: &str) -> Result<Speech, String> {
    let mut columns = line.split('\t');
    let mut next = || columns.next().unwrap_or_default();
    let (source, kana, places) = (next(), next(), next());
    let sources: Vec<usize> = places.split(',').filter_map(|p| p.parse().ok()).collect();
    if sources.len() != kana.chars().count() {
        return Err(format!("位置の数が仮名の文字数と合いません: {line}"));
    }
    Ok(pronounce(source, kana, &sources))
}

fn phrases(utterance: &Utterance, accent: Option<&Model>) -> Vec<String> {
    let last = utterance.phrases.len() - 1;
    let mut scores = accent.map(|model| model.scores(utterance).into_iter());
    let mut out = Vec::new();
    for (i, phrase) in utterance.phrases.iter().enumerate() {
        let morae = mora::split(&phrase.kana);
        let end = if i == last && utterance.question {
            "Question".to_string()
        } else {
            format!("{:?}", phrase.pause)
        };
        let kana: Vec<String> = morae.iter().map(|m| format!("\"{}\"", m.kana())).collect();
        let sources: Vec<String> = morae
            .iter()
            .map(|m| phrase.sources[m.start].to_string())
            .collect();
        let mut json = format!("[[{}],[{}],\"{end}\"", kana.join(","), sources.join(","));
        if let Some(scores) = &mut scores {
            let part = scores.by_ref().take(morae.len());
            let part: Vec<String> = part
                .map(|s| format!("[{},{}]", s.nucleus, s.boundary))
                .collect();
            json += &format!(",[{}]", part.join(","));
        }
        out.push(json + "]");
    }
    out
}
