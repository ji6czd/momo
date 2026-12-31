//! SAPI から渡された断片を、順に行うことの並びにする。

use windows::Win32::Media::Speech::{
    SPVA_Bookmark, SPVA_Pronounce, SPVA_Silence, SPVA_Speak, SPVA_SpellOut, SPVSTATE, SPVTEXTFRAG,
};

/// 読み方の指定（`<rate>`・`<pitch>`・`<volume>`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Voice {
    pub rate: i32,
    pub pitch: i32,
    pub volume: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Step {
    Speak {
        text: String,
        voice: Voice,
        /// 渡された文字列の中での位置と長さ（UTF-16）。
        offset: u32,
        len: u32,
    },
    Silence(u32),
    Bookmark(String),
}

/// 1 度に読みを付ける長さの目安。長い段落でも、すぐに声を出し始めるために分ける。
const LONG: usize = 200;

/// # Safety
/// `fragment` は空か、SAPI が渡した有効な並びの先頭であること。
pub unsafe fn steps(mut fragment: *const SPVTEXTFRAG) -> Vec<Step> {
    let mut out = Vec::new();
    // SAFETY: 呼び出し元の約束どおり、pNext をたどれる。
    while let Some(f) = unsafe { fragment.as_ref() } {
        let units: &[u16] = if f.pTextStart.is_null() {
            &[]
        } else {
            // SAFETY: pTextStart は ulTextLen 文字分ある。
            unsafe { std::slice::from_raw_parts(f.pTextStart.0, f.ulTextLen as usize) }
        };
        push(&mut out, &f.State, units, f.ulTextSrcOffset);
        fragment = f.pNext;
    }
    out
}

#[allow(non_upper_case_globals)] // SAPI の定数名
fn push(out: &mut Vec<Step>, state: &SPVSTATE, units: &[u16], offset: u32) {
    let voice = Voice {
        rate: state.RateAdj,
        pitch: state.PitchAdj.MiddleAdj,
        volume: state.Volume,
    };
    let mut speak = |start: usize, end: usize| {
        let text = String::from_utf16_lossy(&units[start..end]);
        if !text.trim().is_empty() {
            out.push(Step::Speak {
                text,
                voice,
                offset: offset + start as u32,
                len: (end - start) as u32,
            });
        }
    };
    match state.eAction {
        // 発音記号（Pronounce）には対応しない。元の文字を読む。
        SPVA_Speak | SPVA_Pronounce => {
            let mut start = 0;
            for end in ends(units) {
                speak(start, end);
                start = end;
            }
        }
        SPVA_SpellOut => {
            let mut start = 0;
            for c in char::decode_utf16(units.iter().copied()) {
                let end = start + c.map_or(1, char::len_utf16);
                speak(start, end);
                start = end;
            }
        }
        SPVA_Silence => out.push(Step::Silence(state.SilenceMSecs)),
        SPVA_Bookmark => out.push(Step::Bookmark(String::from_utf16_lossy(units))),
        _ => {}
    }
}

/// 区切る位置。改行と、長い行の文末。
fn ends(units: &[u16]) -> Vec<usize> {
    let is = |unit: Option<&u16>, set: &str| {
        unit.and_then(|&u| char::from_u32(u.into()))
            .is_some_and(|c| set.contains(c))
    };
    let mut out = Vec::new();
    let mut start = 0;
    for i in 0..units.len() {
        let sentence_end = i + 1 - start >= LONG
            && is(units.get(i), "。！？")
            && !is(units.get(i + 1), "。！？」』）)”’");
        if is(units.get(i), "\r\n") || sentence_end || i + 1 == units.len() {
            out.push(i + 1);
            start = i + 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Media::Speech::SPVACTIONS;

    fn run(action: SPVACTIONS, text: &str) -> Vec<(String, u32, u32)> {
        let state = SPVSTATE {
            eAction: action,
            ..Default::default()
        };
        let units: Vec<u16> = text.encode_utf16().collect();
        let mut out = Vec::new();
        push(&mut out, &state, &units, 10);
        out.into_iter()
            .map(|step| match step {
                Step::Speak {
                    text, offset, len, ..
                } => (text, offset, len),
                other => panic!("{other:?}"),
            })
            .collect()
    }

    #[test]
    fn lines_are_separate() {
        assert_eq!(
            run(SPVA_Speak, "一行。\r\n\r\n二行"),
            [("一行。\r".into(), 10, 4), ("二行".into(), 17, 2)]
        );
        assert!(run(SPVA_Speak, " \n").is_empty());
    }

    #[test]
    fn long_lines_are_divided_after_a_sentence() {
        let long = "あ".repeat(LONG);
        let text = format!("い。「{long}。」と。{long}。う");
        let parts: Vec<String> = run(SPVA_Speak, &text).into_iter().map(|p| p.0).collect();
        assert_eq!(
            parts,
            [
                format!("い。「{long}。」と。"),
                format!("{long}。"),
                "う".into()
            ]
        );
    }

    #[test]
    fn letters_are_spelled_out() {
        assert_eq!(
            run(SPVA_SpellOut, "点𠮟"),
            [("点".into(), 10, 1), ("𠮟".into(), 11, 2)]
        );
    }
}
