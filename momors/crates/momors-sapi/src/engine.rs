//! SAPI から呼ばれる音声エンジン。

use std::ffi::c_void;
use std::ops::ControlFlow;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, mpsc};

use momors_core::Predictor;
use momors_speech::koyori::{PITCH, SAMPLE_RATE, SPEED, Settings, synthesize};
use momors_speech::{Utterance, accent};
use windows::Win32::Foundation::{E_FAIL, E_POINTER, LPARAM, WPARAM};
use windows::Win32::Media::Audio::{WAVE_FORMAT_PCM, WAVEFORMATEX};
use windows::Win32::Media::Speech::{
    ISpObjectToken, ISpObjectWithToken, ISpObjectWithToken_Impl, ISpTTSEngine, ISpTTSEngine_Impl,
    ISpTTSEngineSite, SPEI_SENTENCE_BOUNDARY, SPEI_TTS_BOOKMARK, SPET_LPARAM_IS_STRING,
    SPET_LPARAM_IS_UNDEFINED, SPEVENT, SPEVENTENUM, SPEVENTLPARAMTYPE, SPVES_ABORT, SPVES_SKIP,
    SPVES_VOLUME, SPVTEXTFRAG,
};
use windows::Win32::System::Com::{CoTaskMemAlloc, CoTaskMemFree};
use windows_core::{GUID, HSTRING, Ref, Result, implement, w};

use crate::model;
use crate::text::{Step, Voice, steps};

/// SPDFID_WaveFormatEx
const WAVE_FORMAT: GUID = GUID::from_u128(0xc31adbae_527f_4ff5_a230_f62bb61ff70c);

#[implement(ISpTTSEngine, ISpObjectWithToken)]
#[derive(Default)]
pub struct Engine {
    token: Mutex<Option<ISpObjectToken>>,
    models: Mutex<Option<Models>>,
}

/// 読みのモデルと、あればアクセントのモデル。
#[derive(Clone)]
struct Models {
    predictor: Arc<Predictor>,
    accent: Option<Arc<accent::Model>>,
}

impl ISpObjectWithToken_Impl for Engine_Impl {
    /// 音声が選ばれたとき。モデルが無ければここで失敗させ、読み上げの途中で黙らないようにする。
    fn SetObjectToken(&self, token: Ref<ISpObjectToken>) -> Result<()> {
        guard(|| {
            let token = token.ok()?;
            let mut models = model::candidates(&model_name(token));
            models.extend(model::candidates(model::DEFAULT));
            *lock(&self.models) = Some(Models {
                predictor: model::load(&models)?,
                accent: model::load_accent(&model::candidates(model::ACCENT)),
            });
            *lock(&self.token) = Some(token.clone());
            Ok(())
        })
    }

    fn GetObjectToken(&self) -> Result<ISpObjectToken> {
        lock(&self.token).clone().ok_or_else(|| E_FAIL.into())
    }
}

impl ISpTTSEngine_Impl for Engine_Impl {
    fn Speak(
        &self,
        _flags: u32,
        _format: *const GUID,
        _wave: *const WAVEFORMATEX,
        fragments: *const SPVTEXTFRAG,
        site: Ref<ISpTTSEngineSite>,
    ) -> Result<()> {
        guard(|| {
            let models = lock(&self.models).clone().ok_or(E_FAIL)?;
            let output = Output {
                site: site.ok()?,
                written: 0,
                volume: 0,
                skip: 0,
            };
            // SAFETY: SAPI が渡した断片の並び。
            output.speak(&models, unsafe { steps(fragments) })
        })
    }

    fn GetOutputFormat(
        &self,
        _target: *const GUID,
        _target_wave: *const WAVEFORMATEX,
        format: *mut GUID,
        wave: *mut *mut WAVEFORMATEX,
    ) -> Result<()> {
        if format.is_null() || wave.is_null() {
            return Err(E_POINTER.into());
        }
        // SAFETY: 書き込み先は SAPI が用意した。確保した領域は SAPI が CoTaskMemFree で解放する。
        unsafe {
            let memory = CoTaskMemAlloc(size_of::<WAVEFORMATEX>()).cast::<WAVEFORMATEX>();
            if memory.is_null() {
                return Err(windows::Win32::Foundation::E_OUTOFMEMORY.into());
            }
            memory.write(WAVEFORMATEX {
                wFormatTag: WAVE_FORMAT_PCM as u16,
                nChannels: 1,
                nSamplesPerSec: SAMPLE_RATE,
                nAvgBytesPerSec: SAMPLE_RATE * 2,
                nBlockAlign: 2,
                wBitsPerSample: 16,
                cbSize: 0,
            });
            *wave = memory;
            *format = WAVE_FORMAT;
        }
        Ok(())
    }
}

/// 1 回の `Speak` の出力先。
struct Output<'a> {
    site: &'a ISpTTSEngineSite,
    /// これまでに書いたバイト数。イベントの位置になる。
    written: u64,
    volume: u16,
    /// これから読み飛ばす文の数。
    skip: i32,
}

type Flow = ControlFlow<()>;

impl Output<'_> {
    fn speak(mut self, models: &Models, steps: Vec<Step>) -> Result<()> {
        // SAFETY: SAPI の呼び出しは、どれも有効な site に対して行う。
        self.volume = unsafe { self.site.GetVolume() }?;
        for step in steps {
            let flow = match step {
                Step::Speak {
                    text,
                    voice,
                    offset,
                    len,
                } => {
                    let (len, offset) = (len as usize, offset as isize);
                    self.event(
                        SPEI_SENTENCE_BOUNDARY,
                        SPET_LPARAM_IS_UNDEFINED,
                        len,
                        offset,
                    )?;
                    self.text(models, &text, voice)?
                }
                Step::Silence(ms) => self.silence(ms)?,
                Step::Bookmark(name) => {
                    let id = leading_number(&name);
                    let name = HSTRING::from(name);
                    // SAPI は、この呼び出しの間に文字列を写す。
                    let name = name.as_ptr() as isize;
                    self.event(SPEI_TTS_BOOKMARK, SPET_LPARAM_IS_STRING, id, name)?;
                    self.check()?
                }
            };
            if flow.is_break() {
                break;
            }
        }
        Ok(())
    }

    fn text(&mut self, models: &Models, text: &str, voice: Voice) -> Result<Flow> {
        // 読めない行があっても、残りは読み上げる。
        let Ok(speech) = momors_speech::read(&models.predictor, text.trim()) else {
            return self.check();
        };
        for utterance in speech.utterances {
            if self.check()?.is_break() {
                return Ok(Flow::Break(()));
            }
            if self.skip > 0 {
                self.skip -= 1;
                continue;
            }
            // SAFETY: 有効な site。
            let rate = unsafe { self.site.GetRate() }? + voice.rate;
            let settings = Settings {
                speed: speed(rate),
                pitch: pitch(voice.pitch),
                ..Settings::default()
            };
            if self
                .utterance(
                    &utterance,
                    models.accent.as_deref(),
                    &settings,
                    voice.volume,
                )?
                .is_break()
            {
                return Ok(Flow::Break(()));
            }
        }
        Ok(Flow::Continue(()))
    }

    /// 合成は別のスレッドで進める。`Write` は再生に合わせて待たされることがあり、その間も合成器を
    /// 押さえていると、同じプロセスのほかの音声まで止まってしまう。
    fn utterance(
        &mut self,
        utterance: &Utterance,
        accent: Option<&accent::Model>,
        settings: &Settings,
        volume: u32,
    ) -> Result<Flow> {
        std::thread::scope(|scope| {
            let (sender, receiver) = mpsc::channel::<Vec<i16>>();
            scope.spawn(move || {
                // 受け取る側がやめていたら、合成もやめる。合成できない文は飛ばす。
                let _ = synthesize(utterance, accent, settings, |pcm| {
                    if sender.send(pcm.to_vec()).is_ok() {
                        Flow::Continue(())
                    } else {
                        Flow::Break(())
                    }
                });
            });
            while let Ok(mut pcm) = receiver.recv() {
                pcm.extend(receiver.try_iter().take(15).flatten());
                if self.check()?.is_break() {
                    return Ok(Flow::Break(()));
                }
                if self.skip > 0 {
                    self.skip -= 1;
                    break;
                }
                self.write(&mut pcm, volume)?;
            }
            Ok(Flow::Continue(()))
        })
    }

    fn silence(&mut self, ms: u32) -> Result<Flow> {
        let mut left = u64::from(ms) * u64::from(SAMPLE_RATE) / 1000;
        while left > 0 {
            if self.check()?.is_break() {
                return Ok(Flow::Break(()));
            }
            let count = left.min(2048);
            self.write(&mut vec![0; count as usize], 100)?;
            left -= count;
        }
        Ok(Flow::Continue(()))
    }

    fn write(&mut self, pcm: &mut [i16], volume: u32) -> Result<()> {
        let volume = i32::from(self.volume.min(100)) * volume.min(100) as i32;
        if volume != 10_000 {
            for sample in pcm.iter_mut() {
                *sample = (i32::from(*sample) * volume / 10_000) as i16;
            }
        }
        let bytes = size_of_val(pcm) as u32;
        // SAFETY: pcm は bytes バイトある。
        unsafe { self.site.Write(pcm.as_ptr().cast::<c_void>(), bytes) }?;
        self.written += u64::from(bytes);
        Ok(())
    }

    /// SAPI からの指示を見る。
    fn check(&mut self) -> Result<Flow> {
        // SAFETY: 有効な site と、書き込める変数。
        unsafe {
            let actions = self.site.GetActions();
            if actions & SPVES_ABORT.0 as u32 != 0 {
                return Ok(Flow::Break(()));
            }
            if actions & SPVES_VOLUME.0 as u32 != 0 {
                self.volume = self.site.GetVolume()?;
            }
            if actions & SPVES_SKIP.0 as u32 != 0 {
                let (mut kind, mut count) = Default::default();
                self.site.GetSkipInfo(&mut kind, &mut count)?;
                // 前へ戻ることはできない。
                self.skip = count.max(0);
                self.site.CompleteSkip(self.skip)?;
            }
        }
        Ok(Flow::Continue(()))
    }

    fn event(
        &self,
        id: SPEVENTENUM,
        kind: SPEVENTLPARAMTYPE,
        wparam: usize,
        lparam: isize,
    ) -> Result<()> {
        let event = SPEVENT {
            // 下の 16 ビットが種類、上の 16 ビットが lParam の型。
            _bitfield: id.0 | kind.0 << 16,
            ulStreamNum: 0,
            ullAudioStreamOffset: self.written,
            wParam: WPARAM(wparam),
            lParam: LPARAM(lparam),
        };
        // SAFETY: イベント 1 つ。
        unsafe { self.site.AddEvents(&event, 1) }
    }
}

/// SAPI の速さ（-10〜10、10 で 3 倍）を、既定の速さからの倍率にする。
fn speed(rate: i32) -> f32 {
    let speed = Settings::default().speed * 3f32.powf(rate as f32 / 10.0);
    speed.clamp(*SPEED.start(), *SPEED.end())
}

/// SAPI の高さ（1 段が 24 分の 1 オクターブ）。
fn pitch(adjust: i32) -> f32 {
    2f32.powf(adjust as f32 / 24.0)
        .clamp(*PITCH.start(), *PITCH.end())
}

fn leading_number(name: &str) -> usize {
    let digits = name.trim_start();
    let end = digits
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(digits.len());
    digits[..end].parse().unwrap_or(0)
}

/// トークンの `ModelFile`（モデルの名前か絶対パス）。
fn model_name(token: &ISpObjectToken) -> String {
    // SAFETY: 有効なトークン。返された文字列は、写してから解放する。
    let configured = unsafe {
        token.GetStringValue(w!("ModelFile")).ok().map(|value| {
            let name = value.to_string();
            CoTaskMemFree(Some(value.0.cast()));
            name
        })
    };
    configured
        .and_then(std::result::Result::ok)
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| model::DEFAULT.into())
}

pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// 想定外の失敗（panic）を、呼び出し元のプロセスへ広げない。
fn guard(work: impl FnOnce() -> Result<()>) -> Result<()> {
    catch_unwind(AssertUnwindSafe(work)).unwrap_or_else(|_| Err(E_FAIL.into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::time::{Duration, Instant};
    use windows::Win32::Media::Speech::{
        ISpEventSink_Impl, ISpTTSEngineSite_Impl, SPVA_Bookmark, SPVA_Silence, SPVA_Speak,
        SPVACTIONS, SPVSKIPTYPE, SPVSTATE,
    };

    /// 書かれた音とイベントをためるだけの出力先。
    #[implement(ISpTTSEngineSite)]
    #[derive(Default)]
    struct Site {
        rate: i32,
        volume: u16,
        /// 何回目の Write の後で中断を求めるか。
        abort_after: Option<u32>,
        writes: AtomicU32,
        log: Arc<Mutex<Log>>,
    }

    #[derive(Default)]
    struct Log {
        pcm: Vec<i16>,
        first_write: Option<Instant>,
        /// (種類, wParam, 位置の標本数)
        events: Vec<(i32, usize, u64)>,
    }

    impl ISpEventSink_Impl for Site_Impl {
        fn AddEvents(&self, events: *const SPEVENT, count: u32) -> Result<()> {
            // SAFETY: 呼び出し元は count 個の並びを渡す。
            for e in unsafe { std::slice::from_raw_parts(events, count as usize) } {
                let at = e.ullAudioStreamOffset / 2;
                let id = e._bitfield & 0xFFFF;
                lock(&self.log).events.push((id, e.wParam.0, at));
            }
            Ok(())
        }
        fn GetEventInterest(&self, _: *mut u64) -> Result<()> {
            Ok(())
        }
    }

    impl ISpTTSEngineSite_Impl for Site_Impl {
        fn GetActions(&self) -> u32 {
            let done = |n| self.writes.load(Ordering::Relaxed) >= n;
            u32::from(self.abort_after.is_some_and(done))
        }
        fn Write(&self, data: *const c_void, bytes: u32) -> Result<u32> {
            self.writes.fetch_add(1, Ordering::Relaxed);
            let mut log = lock(&self.log);
            log.first_write.get_or_insert_with(Instant::now);
            // SAFETY: 呼び出し元は bytes バイトの標本を渡す。
            let pcm = unsafe { std::slice::from_raw_parts(data.cast(), bytes as usize / 2) };
            log.pcm.extend_from_slice(pcm);
            Ok(bytes)
        }
        fn GetRate(&self) -> Result<i32> {
            Ok(self.rate)
        }
        fn GetVolume(&self) -> Result<u16> {
            Ok(self.volume)
        }
        fn GetSkipInfo(&self, _: *mut SPVSKIPTYPE, _: *mut i32) -> Result<()> {
            Ok(())
        }
        fn CompleteSkip(&self, _: i32) -> Result<()> {
            Ok(())
        }
    }

    fn engine() -> ISpTTSEngine {
        engine_with(model::load_accent(&model::candidates(model::ACCENT)))
    }

    fn engine_with(accent: Option<Arc<accent::Model>>) -> ISpTTSEngine {
        let engine = Engine::default();
        *lock(&engine.models) = Some(Models {
            predictor: model::load(&model::candidates(model::DEFAULT)).unwrap(),
            accent,
        });
        engine.into()
    }

    /// 断片を順に読ませて、出力と、最初の音が届くまでの時間を返す。
    fn speak(engine: &ISpTTSEngine, parts: &[(SPVACTIONS, &str)], site: Site) -> (Log, Duration) {
        let texts: Vec<Vec<u16>> = parts.iter().map(|p| p.1.encode_utf16().collect()).collect();
        let mut fragments: Vec<SPVTEXTFRAG> = parts
            .iter()
            .zip(&texts)
            .map(|((action, _), text)| SPVTEXTFRAG {
                State: SPVSTATE {
                    eAction: *action,
                    Volume: 100,
                    SilenceMSecs: 100,
                    ..Default::default()
                },
                pTextStart: windows_core::PCWSTR(text.as_ptr()),
                ulTextLen: text.len() as u32,
                ..Default::default()
            })
            .collect();
        for i in (1..fragments.len()).rev() {
            fragments[i - 1].pNext = &mut fragments[i];
        }
        let log = site.log.clone();
        let site: ISpTTSEngineSite = site.into();
        let start = Instant::now();
        // SAFETY: 断片の並びと文字列は、呼び出しの間生きている。
        unsafe { engine.Speak(0, &WAVE_FORMAT, std::ptr::null(), &fragments[0], &site) }.unwrap();
        let log = std::mem::take(&mut *lock(&log));
        let first = log.first_write.map_or(Duration::MAX, |at| at - start);
        (log, first)
    }

    fn site(rate: i32, volume: u16) -> Site {
        Site {
            rate,
            volume,
            ..Site::default()
        }
    }

    const TEXT: &str = "今日はいい天気ですね。散歩に行きましょう。";

    const LONG: &str = "駅前の喫茶店で友人と待ち合わせて新しくできた図書館まで歩いて行った帰りにパン屋へ寄って焼きたての食パンを一つ買いました。";

    #[test]
    fn bookmarks_are_placed_between_the_sounds() {
        let parts = [
            (SPVA_Bookmark, "1"),
            (SPVA_Speak, TEXT),
            (SPVA_Bookmark, "2"),
            (SPVA_Silence, ""),
            (SPVA_Bookmark, "3"),
        ];
        let (log, _) = speak(&engine(), &parts, site(0, 100));
        let marks: Vec<_> = log
            .events
            .iter()
            .filter(|e| e.0 == SPEI_TTS_BOOKMARK.0)
            .map(|e| (e.1, e.2))
            .collect();
        let end = log.pcm.len() as u64;
        // 100 ミリ秒 = 2,400 標本
        assert_eq!(marks, [(1, 0), (2, end - 2400), (3, end)]);
        assert!(end > 24_000);
    }

    #[test]
    fn rate_and_volume_are_applied() {
        let engine = engine();
        let run = |rate, volume| {
            speak(&engine, &[(SPVA_Speak, TEXT)], site(rate, volume))
                .0
                .pcm
        };
        let (normal, fast) = (run(0, 100), run(10, 100));
        assert!(fast.len() * 2 < normal.len());
        assert!(run(0, 0).iter().all(|&s| s == 0));
        let peak = |pcm: &[i16]| {
            pcm.iter()
                .map(|s| i32::from(s.unsigned_abs()))
                .max()
                .unwrap()
        };
        assert!((peak(&run(0, 50)) * 2 - peak(&normal)).abs() <= 2);
    }

    #[test]
    fn speech_can_be_aborted() {
        let aborted = Site {
            abort_after: Some(2),
            ..site(0, 100)
        };
        let (log, _) = speak(&engine(), &[(SPVA_Speak, &TEXT.repeat(50))], aborted);
        // 2 回分（1 回は多くても 128 標本が 16 個）だけで、残りは合成もしない。
        assert!(log.pcm.len() <= 2 * 16 * 128);
    }

    #[test]
    fn text_without_sound_is_not_an_error() {
        let engine = engine();
        for text in ["", " ", "★", "。", "ー", "\u{0}\u{1}", "😀", "\t"] {
            speak(&engine, &[(SPVA_Speak, text)], site(0, 100));
        }
    }

    /// アクセントのモデルが無くても話せて、あればそれが声に出ること。
    #[test]
    fn the_accent_model_changes_the_voice() {
        let say = |engine| {
            speak(
                &engine,
                &[(SPVA_Speak, "高田さんは点字を読む。")],
                site(0, 100),
            )
            .0
            .pcm
        };
        let nano = say(engine_with(None));
        assert!(nano.len() > 12_000);
        if let Some(accent) = model::load_accent(&model::candidates(model::ACCENT)) {
            assert_ne!(say(engine_with(Some(accent))), nano);
        }
    }

    /// 声が出るまでの時間を表示する（`--ignored --nocapture`）。
    #[test]
    #[ignore]
    fn latency() {
        for (accent, text) in [false, true].into_iter().flat_map(|accent| {
            ["あ", "ファイル", "開く ボタン", TEXT, LONG].map(|text| (accent, text))
        }) {
            let engine = if accent { engine() } else { engine_with(None) };
            let mut times: Vec<_> = (0..20)
                .map(|_| speak(&engine, &[(SPVA_Speak, text)], site(6, 100)).1)
                .collect();
            times.sort();
            println!(
                "アクセントのモデル {accent}・{} 字: 中央 {:?} 最大 {:?}",
                text.chars().count(),
                times[10],
                times[19]
            );
        }
    }

    #[test]
    fn rate_and_pitch_stay_in_range() {
        assert_eq!(speed(0), 1.5);
        assert_eq!(speed(100), 4.0);
        assert_eq!(speed(-100), 0.5);
        assert_eq!(pitch(0), 1.0);
        assert_eq!(pitch(24), 2.0);
        assert_eq!(pitch(-100), 0.5);
    }

    #[test]
    fn bookmark_numbers() {
        assert_eq!(leading_number("12"), 12);
        assert_eq!(leading_number(" 3a"), 3);
        assert_eq!(leading_number("x"), 0);
    }
}
