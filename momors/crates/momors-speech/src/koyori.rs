//! Koyori-TTS Nano での音声合成（feature `koyori`）。
//!
//! 音素・アクセント・無音の長さは [`crate::layout`] が決め、Nano はそれを声にする。
//! Nano から借りるのは、合成と、アクセントの推定と、英語のつづりの読みだけ。

use std::ffi::{CStr, CString, c_char, c_float, c_int, c_void};
use std::ops::{ControlFlow, RangeInclusive};
use std::sync::{Mutex, PoisonError};

use crate::accent::Model;
use crate::layout::{Chunk, Pauses, Phrasing, Score, Token, arrange};
use crate::pronounce::{Phrase, Utterance};

pub const SAMPLE_RATE: u32 = 24_000;
/// 指定できる速さ。
pub const SPEED: RangeInclusive<f32> = 0.5..=4.0;
/// 指定できる声の高さ。
pub const PITCH: RangeInclusive<f32> = 0.5..=2.0;

/// 読み上げ方。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    pub phrasing: Phrasing,
    pub speed: f32,
    /// 声の高さ。元の声を 1 とする。
    pub pitch: f32,
    pub pauses: Pauses,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            phrasing: Phrasing::default(),
            speed: 1.5,
            pitch: 1.0,
            pauses: Pauses::default(),
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("速さは {min} から {max} の間で指定してください: {0}", min = SPEED.start(), max = SPEED.end())]
    Speed(f32),
    #[error("声の高さは {min} から {max} の間で指定してください: {0}", min = PITCH.start(), max = PITCH.end())]
    Pitch(f32),
    #[error("音声を合成できませんでした: {0}")]
    Render(String),
}

type Callback = unsafe extern "C" fn(*mut c_void, *const i16, c_int) -> bool;

unsafe extern "C" {
    fn momo_koyori_max_phones() -> c_int;
    fn momo_koyori_render(
        rows: *const c_float,
        frames: *mut c_int,
        n: c_int,
        speed: c_float,
        pitch: c_float,
        callback: Callback,
        context: *mut c_void,
    ) -> c_int;
    fn momo_koyori_estimate(ids: *const c_int, n: c_int, scores: *mut c_float) -> c_int;
    fn momo_koyori_phone(phone: *const c_char) -> c_int;
    fn momo_koyori_english(word: *const c_char, kana: *mut c_char, size: c_int) -> c_int;
}

/// Nano は内部に静的な領域を持つので、同時に使えるのは 1 つだけ。
static NANO: Mutex<()> = Mutex::new(());

/// 音素 1 つにつき、Nano に渡す 18 列。
type Row = [c_float; 18];

/// 1 文を合成し、できた分（128 標本ずつ）から順に `sink` へ渡す。`sink` が `Break` を返すと、
/// そこで合成をやめて正常に終わる。`accent` が無ければ、アクセントは Nano のモデルで推定する。
///
/// 戻り値は、実際に使った句とアクセント（`ハシ↓ヲ|ワタル↓` の形）。一度に合成できる長さを超えた文は
/// 分けて合成するので、複数になる。読むものの無い文では空になる。
pub fn synthesize<F: FnMut(&[i16]) -> ControlFlow<()>>(
    utterance: &Utterance,
    accent: Option<&Model>,
    settings: &Settings,
    sink: F,
) -> Result<Vec<String>, Error> {
    if !SPEED.contains(&settings.speed) {
        return Err(Error::Speed(settings.speed));
    }
    if !PITCH.contains(&settings.pitch) {
        return Err(Error::Pitch(settings.pitch));
    }
    let _guard = NANO.lock().unwrap_or_else(PoisonError::into_inner);
    let mut accents = Vec::new();
    let mut output = Output {
        sink,
        stopped: false,
    };
    for chunk in chunks(utterance, accent, settings) {
        let rows = rows(&chunk);
        let mut frames: Vec<c_int> = chunk
            .phones
            .iter()
            .map(|p| p.frames.map_or(0, c_int::from))
            .collect();
        // SAFETY: rows と frames は同じ長さで、コールバックは呼び出しの間だけ使われ、
        // context は同じ型の Output を指す。
        let ok = unsafe {
            momo_koyori_render(
                rows.as_ptr().cast(),
                frames.as_mut_ptr(),
                rows.len() as c_int,
                settings.speed,
                settings.pitch,
                forward::<F>,
                std::ptr::from_mut(&mut output).cast(),
            )
        };
        if output.stopped {
            break;
        }
        if ok == 0 {
            return Err(Error::Render(chunk.accent));
        }
        accents.push(chunk.accent);
    }
    Ok(accents)
}

struct Output<F> {
    sink: F,
    stopped: bool,
}

unsafe extern "C" fn forward<F: FnMut(&[i16]) -> ControlFlow<()>>(
    context: *mut c_void,
    pcm: *const i16,
    count: c_int,
) -> bool {
    // SAFETY: synthesize が渡した Output と、Nano が書き終えた count 個の標本。
    let (output, pcm) = unsafe {
        (
            &mut *context.cast::<Output<F>>(),
            std::slice::from_raw_parts(pcm, count as usize),
        )
    };
    output.stopped = (output.sink)(pcm).is_break();
    !output.stopped
}

/// 英語のつづりを仮名にする。[`synthesize`] は自分でこれを行う。
pub fn spell_out(utterance: &mut Utterance) {
    let _guard = NANO.lock().unwrap_or_else(PoisonError::into_inner);
    utterance.phrases.iter_mut().for_each(spell_out_phrase);
}

fn chunks(utterance: &Utterance, accent: Option<&Model>, settings: &Settings) -> Vec<Chunk> {
    let mut utterance = utterance.clone();
    utterance.phrases.iter_mut().for_each(spell_out_phrase);
    // SAFETY: 定数を返すだけ。
    let limit = unsafe { momo_koyori_max_phones() } as usize;
    arrange(
        &utterance,
        settings.phrasing,
        &settings.pauses,
        settings.speed,
        limit,
        |tokens| match accent {
            Some(model) => {
                let mut scores = model.scores(&utterance).into_iter();
                let score = |token: &Token| match token {
                    Token::Mora(_) => scores.next().expect("拍の数は同じ"),
                    _ => Score::default(),
                };
                tokens.iter().map(score).collect()
            }
            None => estimate(tokens),
        },
    )
}

fn rows(chunk: &Chunk) -> Vec<Row> {
    let row = |phone: &crate::layout::Phone| {
        let name = if phone.phone.is_empty() {
            "_"
        } else {
            phone.phone
        };
        let mut row = [0.0; 18];
        row[0] = phone_id(name) as c_float;
        row[1..].copy_from_slice(&phone.position);
        row
    };
    chunk.phones.iter().map(row).collect()
}

fn phone_id(phone: &str) -> c_int {
    let name = CString::new(phone).expect("phones have no NUL");
    // SAFETY: NUL で終わる文字列を渡している。
    let id = unsafe { momo_koyori_phone(name.as_ptr()) };
    assert!(id >= 0, "Nano に無い音素: {phone}");
    id
}

/// Nano のモデルで、下がる所と句の切れ目を推定する。
fn estimate(tokens: &[Token]) -> Vec<Score> {
    let ids: Vec<c_int> = tokens
        .iter()
        .map(|token| match token {
            Token::Pause => 1,
            Token::Question => 2,
            Token::Mora(mora) => mora.index as c_int + 3,
        })
        .collect();
    let mut scores = vec![[0.0f32; 4]; ids.len()];
    // SAFETY: scores は 1 つにつき 4 つの値を持つ。
    let ok = unsafe {
        momo_koyori_estimate(ids.as_ptr(), ids.len() as c_int, scores.as_mut_ptr().cast())
    };
    assert!(ok != 0, "アクセントを推定できませんでした");
    let score = |[nucleus, boundary, ..]: [f32; 4]| Score { nucleus, boundary };
    scores.into_iter().map(score).collect()
}

fn spell_out_phrase(phrase: &mut Phrase) {
    let latin = |c: &char| c.is_ascii_alphabetic();
    let chars: Vec<char> = phrase.kana.chars().collect();
    let sources = std::mem::take(&mut phrase.sources);
    phrase.kana.clear();
    let mut at = 0;
    for run in chars.chunk_by(|a, b| latin(a) == latin(b)) {
        let text: String = run.iter().collect();
        let end = at + run.len();
        if latin(&run[0]) {
            let reading = english(&text);
            phrase
                .sources
                .extend(reading.chars().map(|_| sources[end - 1]));
            phrase.kana += &reading;
        } else {
            phrase.sources.extend_from_slice(&sources[at..end]);
            phrase.kana += &text;
        }
        at = end;
    }
}

fn english(word: &str) -> String {
    let name = CString::new(word).expect("letters only");
    // 1 字の読みは長くて 6 字（ダブリュー）。
    let mut kana = vec![0u8; word.len() * 24 + 256];
    // SAFETY: kana は書き込み先の大きさどおりで、必ず NUL で終わる（snprintf）。
    let ok = unsafe {
        momo_koyori_english(name.as_ptr(), kana.as_mut_ptr().cast(), kana.len() as c_int)
    };
    assert!(ok != 0, "英語の読みが長すぎます: {word}");
    CStr::from_bytes_until_nul(&kana)
        .expect("terminated")
        .to_string_lossy()
        .into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::Length;
    use crate::mora::TABLE;
    use crate::pronounce::{Accent, Pause};

    unsafe extern "C" {
        fn momo_koyori_mora(id: c_int, text: *mut c_char, size: c_int) -> c_int;
        fn momo_koyori_reference(
            text: *const c_char,
            rows: *mut c_float,
            accent: *mut c_char,
            size: c_int,
        ) -> c_int;
    }

    /// 空白は語の間、`、` は読点、`？` は疑問。
    fn utterance(text: &str) -> Utterance {
        let phrases = text
            .trim_end_matches('？')
            .split_inclusive([' ', '、'])
            .map(|part| Phrase {
                kana: part.trim_end_matches([' ', '、']).into(),
                sources: vec![0; part.chars().count()],
                accent: Accent::Auto,
                pause: if part.ends_with('、') {
                    Pause::Comma
                } else {
                    Pause::Word
                },
                joined: false,
            })
            .collect();
        Utterance {
            phrases,
            question: text.ends_with('？'),
            ..Utterance::default()
        }
    }

    #[test]
    fn the_mora_table_matches_nano() {
        for (i, (kana, consonant, vowel)) in TABLE.iter().enumerate() {
            let mut text = [0u8; 64];
            // SAFETY: 大きさどおりの書き込み先を渡している。
            let ok = unsafe { momo_koyori_mora(i as c_int + 3, text.as_mut_ptr().cast(), 64) };
            assert!(ok != 0);
            let text = CStr::from_bytes_until_nul(&text).unwrap();
            assert_eq!(text.to_str(), Ok(&*format!("{kana},{consonant},{vowel}")));
        }
    }

    /// Nano の前半と同じ値を作ること（Nano が仮名を書き換えない文で比べる）。
    #[test]
    fn rows_match_the_original_front_end() {
        for text in [
            "キョーワ、イイ テンキデス",
            "センセーワ トケーヲ ミテ、モー ハチジダト ユート、イソイダ",
            "ハシヲ ワタッテ エキマデ イキマスカ？",
            "ファックスデ オクッタ、チューモンショ？",
            "ア",
        ] {
            let _guard = NANO.lock().unwrap_or_else(PoisonError::into_inner);
            for phrasing in [Phrasing::Estimated, Phrasing::Momo] {
                let input = match phrasing {
                    Phrasing::Estimated => text.replace(' ', ""),
                    Phrasing::Momo => {
                        let body = text.trim_end_matches('？');
                        let tagged = body.replace(' ', ":auto}{").replace('、', ":auto}、{");
                        format!("{{{tagged}:auto}}{}", &text[body.len()..])
                    }
                };
                let mut expected = vec![[0.0f32; 18]; 112];
                let mut accent = [0u8; 1024];
                let c_text = CString::new(input).unwrap();
                // SAFETY: 大きさどおりの書き込み先を渡している。
                let n = unsafe {
                    momo_koyori_reference(
                        c_text.as_ptr(),
                        expected.as_mut_ptr().cast(),
                        accent.as_mut_ptr().cast(),
                        1024,
                    )
                };
                let accent = CStr::from_bytes_until_nul(&accent).unwrap();
                assert!(n > 0, "{text}: {accent:?}");
                let settings = Settings {
                    phrasing,
                    ..Settings::default()
                };
                let chunks = chunks(&utterance(text), None, &settings);
                assert_eq!(chunks.len(), 1, "{text}");
                assert_eq!(accent.to_str(), Ok(&*chunks[0].accent));
                assert_eq!(rows(&chunks[0]), expected[..n as usize], "{text}");
            }
        }
    }

    fn samples(text: &str, settings: &Settings) -> usize {
        let mut samples = 0;
        let count = |pcm: &[i16]| {
            samples += pcm.len();
            ControlFlow::Continue(())
        };
        synthesize(&utterance(text), None, settings, count).unwrap();
        samples
    }

    /// 無音の長さは、指定したとおりに変わること。
    #[test]
    fn pauses_have_the_given_length() {
        let with = |word, comma, speed| {
            let settings = Settings {
                speed,
                pauses: Pauses {
                    word: Length::Ms(word),
                    comma: Length::Ms(comma),
                    follow_speed: false,
                    ..Pauses::default()
                },
                ..Settings::default()
            };
            samples("アメガ フル、カサヲ サス", &settings)
        };
        for speed in [1.0, 3.0] {
            // 160 ミリ秒 = 30 フレーム、320 ミリ秒 = 60 フレーム。
            assert_eq!(with(16, 320, speed) - with(16, 160, speed), 30 * 128);
            // 語の間は 2 か所ある。
            assert_eq!(with(160, 160, speed) - with(16, 160, speed), 2 * 27 * 128);
        }
    }

    #[test]
    fn long_sentences_and_speed() {
        let text = ["ハナオカノ ハハワ"; 10].join(" ");
        let at = |speed| Settings {
            speed,
            ..Settings::default()
        };
        let ignore = |_: &[i16]| ControlFlow::Continue(());
        let accents = synthesize(&utterance(&text), None, &at(1.0), ignore).unwrap();
        assert!(accents.len() > 1);
        let kana = accents.concat().replace(['↓', '|'], "");
        assert_eq!(kana, "ハナオカノハハワ".repeat(10));
        let ratio = samples(&text, &at(1.0)) as f64 / samples(&text, &at(3.0)) as f64;
        assert!((2.5..3.5).contains(&ratio), "{ratio}");
        // 切れ目が 1 つも無くても読める。
        assert!(samples(&"カ".repeat(200), &at(1.0)) > 0);
        assert_eq!(samples("ーー", &at(1.0)), 0);
        let fast = synthesize(&utterance("ア"), None, &at(5.0), ignore);
        assert!(matches!(fast, Err(Error::Speed(_))));
    }

    #[test]
    fn synthesis_can_be_stopped() {
        let text = utterance("アメガ フル、カサヲ サス");
        let mut calls = 0;
        let stop = |_: &[i16]| {
            calls += 1;
            if calls == 3 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        };
        assert!(synthesize(&text, None, &Settings::default(), stop).is_ok());
        assert_eq!(calls, 3);
    }

    #[test]
    fn english_words_are_spelled_out() {
        let spell = |text: &str| {
            let mut u = utterance(text);
            u.phrases[0].sources = (0..text.chars().count()).collect();
            spell_out(&mut u);
            let phrase = u.phrases.remove(0);
            assert_eq!(phrase.sources.len(), phrase.kana.chars().count());
            (phrase.kana, phrase.sources)
        };
        let (kana, sources) = spell("NHKデ");
        assert_eq!(kana, "エヌエイチケイデ");
        assert_eq!(sources, [2, 2, 2, 2, 2, 2, 2, 3]);
        assert_eq!(spell("Windowsヲ").0, "ウィンドウズヲ");
        assert!(english(&"w".repeat(100)).starts_with("ダブリューダブリュー"));
    }
}
