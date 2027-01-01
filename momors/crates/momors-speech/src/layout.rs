//! 1 文を、合成に渡す音素の並びにする。無音の長さとアクセントは、すべてここで決まる。
//!
//! 句の切れ目の決め方と音素の特徴量は、Koyori-TTS Nano（Apache-2.0）から移植し、変更した。
//! 詳しくは `NOTICE.md`。

use crate::mora::{self, Mora};
use crate::pronounce::{Accent, Pause, Utterance};

/// 無音の長さ。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Length {
    /// 合成モデルが前後の音から決める。
    Auto,
    /// ミリ秒。0 なら無音を入れない。
    Ms(u16),
}

impl std::str::FromStr for Length {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        if s == "auto" {
            return Ok(Self::Auto);
        }
        match s.parse() {
            Ok(ms) if ms <= Self::MAX_MS => Ok(Self::Ms(ms)),
            _ => Err(format!(
                "auto か、0 から {} までのミリ秒で指定してください",
                Self::MAX_MS
            )),
        }
    }
}

impl std::fmt::Display for Length {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Ms(ms) => write!(f, "{ms}"),
        }
    }
}

impl Length {
    /// 合成モデルが 1 つの音素に使える長さの上限（180 フレーム）。
    pub const MAX_MS: u16 = 960;
}

/// 場所ごとの無音の長さ。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pauses {
    /// 文の前。0 でも、音の立ち上がりのために約 5 ミリ秒は残る。
    pub start: Length,
    /// 語の間（momo のマスあけ）。0 でなければ、どの語も 1 つの句になり、アクセントが変わる。
    pub word: Length,
    /// 中黒（・）と斜線。
    pub dot: Length,
    /// かぎ括弧と引用符。
    pub quote: Length,
    /// 丸括弧などの括弧。
    pub bracket: Length,
    /// …・―・：・〜 などの記号。
    pub symbol: Length,
    /// 読点。
    pub comma: Length,
    /// 文の後（。！？）。0 でも約 5 ミリ秒は残る。
    pub sentence: Length,
    /// ミリ秒で指定した無音も、読み上げの速さに合わせて縮める。
    pub follow_speed: bool,
}

impl Default for Pauses {
    fn default() -> Self {
        Self {
            start: Length::Ms(0),
            word: Length::Ms(0),
            dot: Length::Ms(0),
            quote: Length::Ms(15),
            bracket: Length::Ms(20),
            symbol: Length::Auto,
            comma: Length::Ms(30),
            sentence: Length::Ms(100),
            follow_speed: false,
        }
    }
}

impl Pauses {
    fn length(&self, pause: Pause) -> Length {
        match pause {
            Pause::Word => self.word,
            Pause::Dot => self.dot,
            Pause::Quote => self.quote,
            Pause::Bracket => self.bracket,
            Pause::Symbol => self.symbol,
            Pause::Comma => self.comma,
            Pause::Sentence => self.sentence,
        }
    }

    fn silence(&self, length: Length, speed: f32) -> Silence {
        match length {
            Length::Auto => Silence::Auto,
            Length::Ms(0) => Silence::None,
            Length::Ms(ms) => {
                let speed = if self.follow_speed { speed } else { 1.0 };
                let frames = f32::from(ms) * FRAMES_PER_MS / speed;
                Silence::Frames((frames.round() as u16).clamp(1, MAX_FRAMES))
            }
        }
    }
}

/// 1 フレームは 24 kHz の 128 標本（約 5.3 ミリ秒）。
const FRAMES_PER_MS: f32 = 24.0 / 128.0;
const MAX_FRAMES: u16 = 180;

/// アクセントと句の切れ目の決め方。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Phrasing {
    /// 句の切れ目もアクセントも推定に任せる。
    #[default]
    Estimated,
    /// momo のマスあけを句の切れ目にする。`Accent::Auto` の句のアクセントだけを推定する。
    Momo,
}

/// 推定の結果（1 拍分）。
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Score {
    /// この拍の直後で下がる見込み。
    pub nucleus: f32,
    /// この拍の直後が句の切れ目である見込み。
    pub boundary: f32,
}

/// アクセントの推定に渡す並び。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Token {
    Mora(Mora),
    Pause,
    Question,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Silence {
    None,
    Auto,
    Frames(u16),
}

/// アクセント句。
#[derive(Debug, Clone, PartialEq)]
struct Group {
    morae: Vec<Mora>,
    /// 直後で下がる拍（0 始まり）。最後の拍なら平板。
    peak: usize,
    after: Silence,
}

impl Group {
    fn phones(&self) -> usize {
        self.morae.iter().map(|m| m.phones().count()).sum()
    }
}

/// 音素 1 つ分。`phone` が空なら無音。
#[derive(Debug, Clone, PartialEq)]
pub struct Phone {
    pub phone: &'static str,
    /// 長さ。`None` なら合成モデルが決める。
    pub frames: Option<u16>,
    /// 合成モデルに渡す、文とアクセント句の中での位置（2 列目から 18 列目）。
    pub position: [f32; 17],
}

/// 一度に合成する分。
#[derive(Debug, Clone, PartialEq)]
pub struct Chunk {
    pub phones: Vec<Phone>,
    /// 句とアクセント（`ハシ'ヲ|ワタル'` の形）。
    pub accent: String,
}

/// 1 文を音素の並びにする。`limit` は一度に合成できる音素の数で、超える文は分ける。
///
/// `estimate` は `tokens` と同じ長さの結果を返すこと。
pub fn arrange(
    utterance: &Utterance,
    phrasing: Phrasing,
    pauses: &Pauses,
    speed: f32,
    limit: usize,
    estimate: impl FnOnce(&[Token]) -> Vec<Score>,
) -> Vec<Chunk> {
    let phrases = spoken(utterance, pauses);
    if phrases.is_empty() {
        return Vec::new();
    }
    let scores = scores(&phrases, utterance.question, estimate);
    let mut groups = Vec::new();
    // 休止までのひと続きごとに決める。長さを 0 にした読点も、句の切れ目ではある。
    for run in phrases
        .iter()
        .zip(&scores)
        .collect::<Vec<_>>()
        .chunk_by(|a, _| !a.0.pause.is_breath())
    {
        match phrasing {
            Phrasing::Estimated => estimated_groups(run, &mut groups, pauses, speed),
            Phrasing::Momo => groups.extend(run.iter().map(|(phrase, scores)| {
                let last = phrase.morae.len() - 1;
                Group {
                    morae: phrase.morae.clone(),
                    peak: match phrase.accent {
                        Accent::Auto => highest(scores),
                        Accent::Flat => last,
                        Accent::Fall(mora) => usize::from(mora).saturating_sub(1).min(last),
                    },
                    after: pauses.silence(pauses.length(phrase.pause), speed),
                }
            })),
        }
    }
    if let Some(last) = groups.last_mut() {
        last.after = at_least_one(pauses.silence(pauses.sentence, speed));
    }
    let start = at_least_one(pauses.silence(pauses.start, speed));
    let mut chunks = Vec::new();
    divide(groups, start, limit, &mut |groups, start, last| {
        chunks.push(chunk(&groups, start, last && utterance.question));
    });
    chunks
}

struct Spoken {
    morae: Vec<Mora>,
    accent: Accent,
    pause: Pause,
}

/// 拍に分ける。読むものの無い句は、後の休止だけを前の句に移す。
fn spoken(utterance: &Utterance, pauses: &Pauses) -> Vec<Spoken> {
    let mut out: Vec<Spoken> = Vec::new();
    let mut joined = false;
    for phrase in &utterance.phrases {
        let morae = mora::split(&phrase.kana);
        match out.last_mut() {
            Some(last) if morae.is_empty() => last.pause = last.pause.max(phrase.pause),
            // 無音を入れない閉じ括弧の後は、同じ句として続ける（「8時だ」と）。
            Some(last) if joined => {
                last.morae.extend(morae);
                last.pause = phrase.pause;
            }
            _ if morae.is_empty() => {}
            _ => out.push(Spoken {
                morae,
                accent: phrase.accent,
                pause: phrase.pause,
            }),
        }
        joined = phrase.joined && pauses.length(phrase.pause) == Length::Ms(0);
    }
    out
}

/// 句ごとの推定の結果。語の間の無音の長さを変えても、推定は変わらない。
fn scores(
    phrases: &[Spoken],
    question: bool,
    estimate: impl FnOnce(&[Token]) -> Vec<Score>,
) -> Vec<Vec<Score>> {
    let mut tokens = Vec::new();
    for (i, phrase) in phrases.iter().enumerate() {
        tokens.extend(phrase.morae.iter().copied().map(Token::Mora));
        if i + 1 == phrases.len() {
            if question {
                tokens.push(Token::Question);
            }
        } else if phrase.pause.is_breath() {
            tokens.push(Token::Pause);
        }
    }
    let all = estimate(&tokens);
    assert_eq!(all.len(), tokens.len());
    let mut morae = tokens
        .iter()
        .zip(all)
        .filter(|(t, _)| matches!(t, Token::Mora(_)))
        .map(|(_, score)| score);
    phrases
        .iter()
        .map(|p| morae.by_ref().take(p.morae.len()).collect())
        .collect()
}

fn highest(scores: &[Score]) -> usize {
    let mut best = 0;
    for (i, score) in scores.iter().enumerate() {
        if score.nucleus > scores[best].nucleus {
            best = i;
        }
    }
    best
}

/// 句の切れ目も推定で決める。無音を入れる所では必ず切る。
fn estimated_groups(
    run: &[(&Spoken, &Vec<Score>)],
    out: &mut Vec<Group>,
    pauses: &Pauses,
    speed: f32,
) {
    let morae: Vec<Mora> = run.iter().flat_map(|(p, _)| p.morae.clone()).collect();
    let scores: Vec<Score> = run.iter().flat_map(|(_, s)| (*s).clone()).collect();
    let mut after = vec![None; morae.len()];
    for end in boundaries(&scores) {
        after[end - 1] = Some(Silence::None);
    }
    let mut end = 0;
    for (phrase, _) in run {
        end += phrase.morae.len();
        let silence = pauses.silence(pauses.length(phrase.pause), speed);
        if silence != Silence::None || end == morae.len() {
            after[end - 1] = Some(silence);
        }
    }
    let mut start = 0;
    for (i, silence) in after.into_iter().enumerate() {
        if let Some(after) = silence {
            out.push(Group {
                morae: morae[start..=i].to_vec(),
                peak: highest(&scores[start..=i]),
                after,
            });
            start = i + 1;
        }
    }
}

/// 句の切れ目（終わりの位置）を後ろから順に返す。どの句も下がる所をちょうど 1 つ持つとして、
/// 全体の見込みが最も高い分け方を選ぶ（Koyori-TTS Nano の `decodeGroups` と同じ計算）。
fn boundaries(scores: &[Score]) -> Vec<usize> {
    let mut begin = vec![0; scores.len()];
    let (mut left, mut pending) = (0, 0);
    let (mut empty, mut full) = (0.0f32, -1e12f32);
    for (i, score) in scores.iter().enumerate() {
        let started = empty + 1.5 * score.nucleus;
        if started > full {
            full = started;
            left = pending;
        }
        begin[i] = left;
        let closed = full + score.boundary + 1.5;
        if closed > empty {
            empty = closed;
            pending = i + 1;
        }
    }
    let mut out = Vec::new();
    let mut end = scores.len();
    while end > 0 {
        out.push(end);
        end = begin[end - 1];
    }
    out
}

/// 文の端の無音は、音の立ち上がりと終わりのために 1 フレームは残す。
fn at_least_one(silence: Silence) -> Silence {
    match silence {
        Silence::None => Silence::Frames(1),
        other => other,
    }
}

/// `limit` を超える間、半分に分ける。真ん中に近い休止、句の切れ目、拍の順に選ぶ。
fn divide(
    mut groups: Vec<Group>,
    start: Silence,
    limit: usize,
    emit: &mut impl FnMut(Vec<Group>, Silence, bool),
) {
    fn go(
        mut groups: Vec<Group>,
        start: Silence,
        last: bool,
        limit: usize,
        emit: &mut impl FnMut(Vec<Group>, Silence, bool),
    ) {
        let silent = |g: &Group| usize::from(g.after != Silence::None);
        let total: usize = 1 + groups.iter().map(|g| g.phones() + silent(g)).sum::<usize>();
        if total <= limit {
            return emit(groups, start, last);
        }
        let nearest = |only_silent: bool| {
            let mut before = 0;
            groups[..groups.len() - 1]
                .iter()
                .enumerate()
                .map(|(i, group)| {
                    before += group.phones();
                    (total.abs_diff(2 * before), i + 1, silent(group) == 1)
                })
                .filter(|&(.., silent)| silent || !only_silent)
                .min()
                .map(|(_, at, _)| at)
        };
        let at = nearest(true).or_else(|| nearest(false)).unwrap_or_else(|| {
            let (a, b) = halves(&groups[0]);
            groups = vec![a, b];
            1
        });
        let rest = groups.split_off(at);
        // 切れ目の無音は、前と後ろに半分ずつ分ける。
        let end = groups.last_mut().expect("at > 0");
        let next = match end.after {
            Silence::None | Silence::Auto => 1,
            Silence::Frames(n) => (n / 2).max(1),
        };
        end.after = match end.after {
            Silence::None => Silence::Frames(1),
            Silence::Auto => Silence::Auto,
            Silence::Frames(n) => Silence::Frames((n - n / 2).max(1)),
        };
        go(groups, start, false, limit, emit);
        go(rest, Silence::Frames(next), last, limit, emit);
    }
    if let Some(last) = groups.last_mut() {
        last.after = at_least_one(last.after);
    }
    go(groups, start, true, limit, emit);
}

/// 1 つの句を拍の間で分ける。下がる拍を含まない側は、前なら平板、後ろなら 1 拍目で下がる形にする。
fn halves(group: &Group) -> (Group, Group) {
    let at = group.morae.len() / 2;
    let (a, b) = group.morae.split_at(at);
    let first = Group {
        morae: a.to_vec(),
        peak: group.peak.min(at - 1),
        after: Silence::None,
    };
    let second = Group {
        morae: b.to_vec(),
        peak: group.peak.saturating_sub(at),
        after: group.after,
    };
    (first, second)
}

fn chunk(groups: &[Group], start: Silence, question: bool) -> Chunk {
    let silence = |silence: Silence| Phone {
        phone: "",
        frames: match silence {
            Silence::Frames(n) => Some(n),
            _ => None,
        },
        position: [0.0; 17],
    };
    let mut phones = vec![silence(start)];
    let mut accent = String::new();
    let mut left = groups.len();
    for run in groups.chunk_by(|a, _| a.after == Silence::None) {
        left -= run.len();
        for (g, group) in run.iter().enumerate() {
            let count = group.morae.len();
            for (i, mora) in group.morae.iter().enumerate() {
                accent += mora.kana();
                if i == group.peak {
                    accent.push('\'');
                }
                for phone in mora.phones() {
                    let mut position = [0.0; 17];
                    position[9] = i as f32 - group.peak as f32;
                    position[10] = (i + 1) as f32;
                    position[11] = (count - i) as f32;
                    position[12] = count as f32;
                    position[13] = (group.peak + 1) as f32;
                    position[14] = flag(question && left == 0 && g + 1 == run.len());
                    position[15] = (g + 1) as f32;
                    position[16] = (run.len() - g) as f32;
                    phones.push(Phone {
                        phone,
                        frames: None,
                        position,
                    });
                }
            }
            if g + 1 < run.len() {
                accent.push('|');
            }
        }
        phones.push(silence(run.last().expect("not empty").after));
        if left > 0 {
            accent.push('、');
        }
    }
    if question {
        accent.push('？');
    }
    // 文全体と、前後の無音までの間での位置。
    let count = phones.len();
    let silent: Vec<bool> = phones.iter().map(|p| p.phone.is_empty()).collect();
    for (i, phone) in phones.iter_mut().enumerate() {
        let before = silent[..i].iter().rposition(|&s| s);
        let after = silent[i + 1..].iter().position(|&s| s).map(|k| i + 1 + k);
        let (l, r) = (before.map_or(-1.0, |l| l as f32), after.unwrap_or(count));
        let (at, n, r) = (i as f32, count as f32, r as f32);
        phone.position[..9].copy_from_slice(&[
            at,
            n - at,
            at / n,
            at - l,
            r - at,
            (at - l) / (r - l),
            flag(before.is_some_and(|l| l > 0)),
            flag(after.is_some_and(|r| r < count - 1)),
            flag(question),
        ]);
    }
    Chunk { phones, accent }
}

fn flag(on: bool) -> f32 {
    if on { 1.0 } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pronounce::Phrase;

    fn utterance(phrases: &[(&str, Pause)]) -> Utterance {
        Utterance {
            phrases: phrases
                .iter()
                .map(|&(kana, pause)| Phrase {
                    kana: kana.into(),
                    sources: Vec::new(),
                    accent: Accent::Fall(1),
                    pause,
                    joined: false,
                })
                .collect(),
            question: false,
            ..Utterance::default()
        }
    }

    /// 休止の長さはどれも合成モデルが決め、語はあけない。
    fn auto() -> Pauses {
        Pauses {
            start: Length::Auto,
            word: Length::Ms(0),
            dot: Length::Ms(0),
            quote: Length::Ms(0),
            bracket: Length::Auto,
            symbol: Length::Auto,
            comma: Length::Auto,
            sentence: Length::Auto,
            follow_speed: true,
        }
    }

    fn lay(u: &Utterance, pauses: &Pauses, speed: f32, limit: usize) -> Vec<Chunk> {
        arrange(u, Phrasing::Momo, pauses, speed, limit, |t| {
            vec![Score::default(); t.len()]
        })
    }

    /// 無音だけを、`-`（モデルが決める）かフレーム数で書く。
    fn show(chunks: &[Chunk]) -> Vec<String> {
        let phone = |p: &Phone| match (p.phone, p.frames) {
            ("", None) => "-".to_string(),
            ("", Some(n)) => n.to_string(),
            (phone, _) => phone.to_string(),
        };
        let line = |c: &Chunk| c.phones.iter().map(phone).collect::<Vec<_>>().join(" ");
        chunks.iter().map(line).collect()
    }

    #[test]
    fn each_kind_of_pause_has_its_own_length() {
        let u = utterance(&[
            ("ア", Pause::Word),
            ("イ", Pause::Comma),
            ("ウ", Pause::Bracket),
            ("エ", Pause::Sentence),
        ]);
        assert_eq!(show(&lay(&u, &auto(), 1.0, 64)), ["- a i - u - e -"]);
        let mut pauses = Pauses {
            start: Length::Ms(0),
            word: Length::Ms(16),
            comma: Length::Ms(160),
            bracket: Length::Ms(0),
            sentence: Length::Ms(320),
            ..auto()
        };
        assert_eq!(show(&lay(&u, &pauses, 1.0, 64)), ["1 a 3 i 30 u e 60"]);
        assert_eq!(show(&lay(&u, &pauses, 3.0, 64)), ["1 a 1 i 10 u e 20"]);
        pauses.follow_speed = false;
        assert_eq!(show(&lay(&u, &pauses, 3.0, 64)), ["1 a 3 i 30 u e 60"]);
    }

    #[test]
    fn long_sentences_are_divided() {
        let u = utterance(&[
            ("アア", Pause::Word),
            ("イイ", Pause::Comma),
            ("ウウウウ", Pause::Sentence),
        ]);
        let pauses = Pauses {
            comma: Length::Ms(160),
            ..auto()
        };
        // 休止で分け、無音は前後に半分ずつ。
        assert_eq!(
            show(&lay(&u, &pauses, 1.0, 8)),
            ["- a a i i 15", "15 u u u u -"]
        );
        // 休止が無ければ句の切れ目、それも無ければ拍の間。
        assert_eq!(
            show(&lay(&u, &pauses, 1.0, 5)),
            ["- a a 1", "1 i i 15", "15 u u 1", "1 u u -"]
        );
    }

    #[test]
    fn quoted_words_join_the_particle_only_without_a_pause() {
        let mut u = utterance(&[("ハチジダ", Pause::Quote), ("ト", Pause::Sentence)]);
        u.phrases[0].joined = true;
        let accent = |pauses: &Pauses| lay(&u, pauses, 1.0, 64)[0].accent.clone();
        assert_eq!(accent(&auto()), "ハ'チジダト");
        let pauses = Pauses {
            quote: Length::Ms(50),
            ..auto()
        };
        assert_eq!(accent(&pauses), "ハ'チジダ、ト'");
    }

    #[test]
    fn word_pauses_do_not_change_the_estimate() {
        let u = utterance(&[("ハシヲ", Pause::Word), ("ワタル", Pause::Sentence)]);
        for word in [Length::Ms(0), Length::Ms(40), Length::Auto] {
            let pauses = Pauses { word, ..auto() };
            arrange(&u, Phrasing::Estimated, &pauses, 1.0, 64, |tokens| {
                assert_eq!(tokens.len(), 6);
                vec![Score::default(); tokens.len()]
            });
        }
    }

    #[test]
    fn nothing_to_read() {
        let u = utterance(&[("ーー", Pause::Comma)]);
        assert!(lay(&u, &auto(), 1.0, 64).is_empty());
        let u = utterance(&[
            ("ネ", Pause::Word),
            ("ーー", Pause::Comma),
            ("ア", Pause::Sentence),
        ]);
        assert_eq!(show(&lay(&u, &auto(), 1.0, 64)), ["- n e - a -"]);
    }

    #[test]
    fn lengths_are_parsed() {
        assert_eq!("auto".parse(), Ok(Length::Auto));
        assert_eq!("960".parse(), Ok(Length::Ms(960)));
        assert!("961".parse::<Length>().is_err());
        assert!("-1".parse::<Length>().is_err());
    }
}
