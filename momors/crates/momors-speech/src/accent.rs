//! momo のアクセントのモデル（`.mba`）。
//!
//! 元の漢字と仮名から、拍ごとに「直後で下がる」「直後が句の切れ目」の 2 つの点数を出す。句への分け方は
//! [`crate::layout`] が決める。手がかりの作り方とネットワークは `trainer/momo-accent-train/accent_model.py` と同じで、
//! 片方だけを変えてはいけない。

use std::collections::HashMap;
use std::path::Path;

use crate::layout::Score;
use crate::mora::{self, TABLE};
use crate::pronounce::Utterance;

const MAGIC: &[u8; 5] = b"MOMA\x01";
/// 原文の前後何字を見るか。
const SPAN: usize = 3;
const AROUND: usize = 2 * SPAN + 1;
const KERNEL: usize = 5;
/// 字の種類・拍ごとの印の、それぞれの値の数。
const TYPES: usize = 7;
const FLAGS: [usize; 5] = [6, 6, 9, 2, 2];

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("アクセントのモデルを読めません: {0}")]
    Io(#[from] std::io::Error),
    #[error("アクセントのモデルの形式が違います")]
    Format,
}

/// 行列。計算しやすいよう、入力ごとに出力への重みを並べて持つ。
#[derive(Debug)]
struct Matrix {
    inputs: usize,
    outputs: usize,
    weights: Vec<f32>,
}

impl Matrix {
    fn row(&self, input: usize) -> &[f32] {
        &self.weights[input * self.outputs..][..self.outputs]
    }

    /// `y += x・W`
    fn add_to(&self, y: &mut [f32], x: &[f32]) {
        debug_assert_eq!((x.len(), y.len()), (self.inputs, self.outputs));
        let blocks = self.weights.chunks_exact(4 * self.outputs);
        let rest = blocks.remainder().chunks_exact(self.outputs);
        let (xs, last) = x.as_chunks::<4>();
        for (w, x) in rest.zip(last) {
            for (y, w) in y.iter_mut().zip(w) {
                *y += x * w;
            }
        }
        for (block, x) in blocks.zip(xs) {
            let (a, b) = block.split_at(2 * self.outputs);
            let ((a, b), (c, d)) = (a.split_at(self.outputs), b.split_at(self.outputs));
            for ((((y, a), b), c), d) in y.iter_mut().zip(a).zip(b).zip(c).zip(d) {
                *y += x[0] * a + x[1] * b + x[2] * c + x[3] * d;
            }
        }
    }
}

#[derive(Debug)]
struct Layer {
    /// 正規化の倍率とずらし。
    scale: Vec<f32>,
    shift: Vec<f32>,
    /// 位置（前後 2 拍）ごとの重み。
    kernel: Vec<Matrix>,
    bias: Vec<f32>,
}

/// アクセントのモデル。
#[derive(Debug)]
pub struct Model {
    chars: HashMap<char, usize>,
    /// [`TABLE`] の行番号 → 埋め込みの行。学習に出なかった仮名は 0。
    kana_rows: Vec<usize>,
    char_vectors: Matrix,
    type_vectors: Matrix,
    kana_vectors: Matrix,
    flag_vectors: Vec<Matrix>,
    input: (Matrix, Vec<f32>),
    layers: Vec<Layer>,
    output: (Matrix, Vec<f32>),
}

impl Model {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, Error> {
        Self::from_bytes(&std::fs::read(path)?)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        let mut r = Bytes(bytes);
        if r.take(MAGIC.len())? != MAGIC {
            return Err(Error::Format);
        }
        let (width, layers) = (r.size()?, r.size()?);
        let mut chars = HashMap::new();
        // 0 は文の外、1 は知らない字。
        let count = r.size()?;
        for i in 0..count {
            let c = char::from_u32(r.u32()?).ok_or(Error::Format)?;
            chars.insert(c, i + 2);
        }
        let mut kana_rows = vec![0; TABLE.len()];
        let kana = r.size()?;
        for i in 0..kana {
            let length = r.size()?;
            let name = std::str::from_utf8(r.take(length)?).map_err(|_| Error::Format)?;
            let row = TABLE.iter().position(|(k, ..)| *k == name);
            kana_rows[row.ok_or(Error::Format)?] = i + 1;
        }
        let char_vectors = r.embedding(count + 2)?;
        let type_vectors = r.embedding(TYPES)?;
        let kana_vectors = r.embedding(kana + 1)?;
        let flag_vectors = FLAGS
            .iter()
            .map(|&n| r.embedding(n))
            .collect::<Result<Vec<_>, _>>()?;
        let inputs = AROUND * (char_vectors.outputs + type_vectors.outputs)
            + kana_vectors.outputs
            + flag_vectors.iter().map(|m| m.outputs).sum::<usize>();
        let input = (r.linear(inputs, width, 1)?.remove(0), r.floats(width)?);
        let layers = (0..layers)
            .map(|_| {
                Ok(Layer {
                    scale: r.floats(width)?,
                    shift: r.floats(width)?,
                    kernel: r.linear(width, width, KERNEL)?,
                    bias: r.floats(width)?,
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let output = (r.linear(width, 2, 1)?.remove(0), r.floats(2)?);
        if !r.0.is_empty() {
            return Err(Error::Format);
        }
        Ok(Self {
            chars,
            kana_rows,
            char_vectors,
            type_vectors,
            kana_vectors,
            flag_vectors,
            input,
            layers,
            output,
        })
    }

    /// 拍（[`mora::split`] で分けたもの）ごとの点数。
    pub fn scores(&self, utterance: &Utterance) -> Vec<Score> {
        let morae = features(utterance);
        let width = self.input.1.len();
        let mut hidden: Vec<f32> = Vec::with_capacity(morae.len() * width);
        let mut x = Vec::with_capacity(self.input.0.inputs);
        for m in &morae {
            x.clear();
            for d in 0..AROUND {
                let c = (m.source + d)
                    .checked_sub(SPAN)
                    .and_then(|i| utterance.source.get(i))
                    .copied();
                let row = c.map_or(0, |c| self.chars.get(&c).copied().unwrap_or(1));
                x.extend(self.char_vectors.row(row));
                x.extend(self.type_vectors.row(char_type(c)));
            }
            x.extend(self.kana_vectors.row(self.kana_rows[m.kana]));
            for (vectors, &flag) in self.flag_vectors.iter().zip(&m.flags) {
                x.extend(vectors.row(flag));
            }
            let mut y = self.input.1.clone();
            self.input.0.add_to(&mut y, &x);
            hidden.extend(y.iter().map(|v| v.max(0.0)));
        }
        for layer in &self.layers {
            let normal: Vec<f32> = hidden
                .chunks_exact(width)
                .flat_map(|h| normalize(h, layer))
                .collect();
            for (i, h) in hidden.chunks_exact_mut(width).enumerate() {
                let mut y = layer.bias.clone();
                for (k, weights) in layer.kernel.iter().enumerate() {
                    if let Some(at) = (i + k).checked_sub(KERNEL / 2).filter(|&t| t < morae.len()) {
                        weights.add_to(&mut y, &normal[at * width..][..width]);
                    }
                }
                for (h, y) in h.iter_mut().zip(y) {
                    *h += y.max(0.0);
                }
            }
        }
        hidden
            .chunks_exact(width)
            .map(|h| {
                let mut y = self.output.1.clone();
                self.output.0.add_to(&mut y, h);
                // 出力は対数オッズ。`layout::boundaries` が掛ける 1.5 と足す 1.5 を打ち消す。
                Score {
                    nucleus: y[0] / 1.5,
                    boundary: y[1] - 1.5,
                }
            })
            .collect()
    }
}

fn normalize<'a>(h: &'a [f32], layer: &'a Layer) -> impl Iterator<Item = f32> + 'a {
    let n = h.len() as f32;
    let mean = h.iter().sum::<f32>() / n;
    let variance = h.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n;
    let scale = 1.0 / (variance + 1e-5).sqrt();
    h.iter()
        .zip(&layer.scale)
        .zip(&layer.shift)
        .map(move |((v, a), b)| (v - mean) * scale * a + b)
}

struct Features {
    /// 原文の文字位置。
    source: usize,
    /// [`TABLE`] の行番号。
    kana: usize,
    /// 同じ字から出た拍の中での位置、その残り、後の区切り、語の頭か、語の終わりか。
    flags: [usize; 5],
}

fn features(utterance: &Utterance) -> Vec<Features> {
    let mut out: Vec<Features> = Vec::new();
    for (i, phrase) in utterance.phrases.iter().enumerate() {
        let pause = if utterance.question && i + 1 == utterance.phrases.len() {
            8
        } else {
            1 + phrase.pause as usize
        };
        let start = out.len();
        for m in mora::split(&phrase.kana) {
            out.push(Features {
                source: phrase.sources[m.start],
                kana: m.index,
                flags: [0; 5],
            });
        }
        let word = &mut out[start..];
        for i in 1..word.len() {
            if word[i].source == word[i - 1].source {
                word[i].flags[0] = (word[i - 1].flags[0] + 1).min(5);
            }
        }
        for i in (1..word.len()).rev() {
            if word[i].source == word[i - 1].source {
                word[i - 1].flags[1] = (word[i].flags[1] + 1).min(5);
            }
        }
        if let [first, ..] = word {
            first.flags[3] = 1;
        }
        if let [.., last] = word {
            last.flags[4] = 1;
        }
        // 読むものの無い句の区切りは、前の句に移す。
        if let Some(last) = out.last_mut() {
            last.flags[2] = last.flags[2].max(pause);
        }
    }
    out
}

fn char_type(c: Option<char>) -> usize {
    match c {
        None => 0,
        Some('\u{3040}'..='\u{309F}') => 1,
        Some('\u{30A0}'..='\u{30FF}') => 2,
        Some('0'..='9') => 3,
        Some('A'..='Z' | 'a'..='z') => 4,
        Some('々' | '〇' | '\u{3400}'..='\u{9FFF}' | '\u{10000}'..) => 5,
        Some(_) => 6,
    }
}

struct Bytes<'a>(&'a [u8]);

impl<'a> Bytes<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        let (head, rest) = self.0.split_at_checked(n).ok_or(Error::Format)?;
        self.0 = rest;
        Ok(head)
    }

    fn u32(&mut self) -> Result<u32, Error> {
        let bytes = self.take(4)?.try_into().expect("4 bytes");
        Ok(u32::from_le_bytes(bytes))
    }

    /// 個数や大きさ。壊れたファイルで大きな領域を取らないよう、上限を設ける。
    fn size(&mut self) -> Result<usize, Error> {
        let n = self.u32()? as usize;
        if n > 1 << 16 {
            return Err(Error::Format);
        }
        Ok(n)
    }

    fn floats(&mut self, n: usize) -> Result<Vec<f32>, Error> {
        let (bytes, _) = self.take(4 * n)?.as_chunks::<4>();
        Ok(bytes.iter().map(|&b| f32::from_le_bytes(b)).collect())
    }

    /// 行ごとの倍率と int8 の並び。
    fn quantized(&mut self, rows: usize, columns: usize) -> Result<Vec<f32>, Error> {
        let scales = self.floats(rows)?;
        let bytes = self.take(rows.checked_mul(columns).ok_or(Error::Format)?)?;
        let values = bytes.iter().enumerate();
        Ok(values
            .map(|(i, &b)| f32::from(b as i8) * scales[i / columns])
            .collect())
    }

    fn embedding(&mut self, rows: usize) -> Result<Matrix, Error> {
        let outputs = self.size()?;
        if outputs == 0 {
            return Err(Error::Format);
        }
        Ok(Matrix {
            inputs: rows,
            outputs,
            weights: self.quantized(rows, outputs)?,
        })
    }

    /// ファイルでは 出力 → 入力 → 位置 の順に並ぶ。位置ごとの行列に分ける。
    fn linear(
        &mut self,
        inputs: usize,
        outputs: usize,
        places: usize,
    ) -> Result<Vec<Matrix>, Error> {
        if inputs == 0 || outputs == 0 {
            return Err(Error::Format);
        }
        let all = self.quantized(outputs, inputs * places)?;
        let matrix = |place| Matrix {
            inputs,
            outputs,
            weights: (0..inputs)
                .flat_map(|i| (0..outputs).map(move |o| (i, o)))
                .map(|(i, o)| all[(o * inputs + i) * places + place])
                .collect(),
        };
        Ok((0..places).map(matrix).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Pause, pronounce};

    #[test]
    fn broken_files_are_refused() {
        for bytes in [
            &b""[..],
            b"MOMA\x01",
            b"MOMA\x02\0\0\0\0",
            b"MOMA\x01\xff\xff\xff\xff\xff\xff\xff\xff",
        ] {
            assert!(matches!(Model::from_bytes(bytes), Err(Error::Format)));
        }
    }

    #[test]
    fn features_of_a_question() {
        // 「点字？」… 点=テン 字=ジ
        let speech = pronounce(
            "点字は、何？",
            "テンジワ、ナニ？",
            &[0, 0, 1, 2, 3, 4, 4, 5],
        );
        let all = features(&speech.utterances[0]);
        let flags: Vec<_> = all.iter().map(|f| (f.source, f.flags)).collect();
        let comma = 1 + Pause::Comma as usize;
        assert_eq!(
            flags,
            [
                (0, [0, 1, 0, 1, 0]),
                (0, [1, 0, 0, 0, 0]),
                (1, [0, 0, 0, 0, 0]),
                (2, [0, 0, comma, 0, 1]),
                (4, [0, 1, 0, 1, 0]),
                (4, [1, 0, 8, 0, 1]),
            ]
        );
    }
}
