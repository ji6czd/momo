//! `momo-speech` — 漢字かな交じり文を読みと句に分ける。feature `koyori` では WAV も作る。

use std::io::{self, BufRead};
use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use momors_core::{Predictor, PredictorConfig};

/// 漢字かな交じり文を読み上げる。文を省略すると標準入力から 1 行ずつ読む。
#[derive(Debug, Parser)]
#[command(name = "momo-speech", version)]
struct Cli {
    /// 読み上げる文
    text: Option<String>,

    /// momo のモデルファイル（.mbm）
    #[arg(long)]
    model_file: PathBuf,

    #[cfg(feature = "koyori")]
    #[command(flatten)]
    voice: voice::Args,
}

fn main() -> ExitCode {
    match run(&Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: &Cli) -> Result<(), String> {
    let predictor =
        Predictor::load(PredictorConfig::new(&cli.model_file)).map_err(|e| e.to_string())?;
    let lines: Vec<String> = match &cli.text {
        Some(text) => vec![text.clone()],
        None => io::stdin()
            .lock()
            .lines()
            .collect::<Result<_, _>>()
            .map_err(|e| e.to_string())?,
    };
    #[cfg(feature = "koyori")]
    let mut voice = voice::Voice::new(&cli.voice)?;
    for line in lines.iter().filter(|l| !l.trim().is_empty()) {
        let speech = momors_speech::read(&predictor, line).map_err(|e| e.to_string())?;
        if !speech.skipped.is_empty() {
            eprintln!(
                "読み飛ばした文字: {}",
                speech.skipped.iter().collect::<String>()
            );
        }
        for utterance in speech.utterances {
            println!("{utterance}");
            #[cfg(feature = "koyori")]
            voice.speak(utterance)?;
        }
    }
    #[cfg(feature = "koyori")]
    voice.finish()?;
    Ok(())
}

#[cfg(feature = "koyori")]
mod voice {
    use std::ops::ControlFlow;
    use std::path::PathBuf;

    use clap::ValueEnum;
    use momors_speech::accent::Model;
    use momors_speech::koyori::{Error, SAMPLE_RATE, Settings, synthesize};
    use momors_speech::layout::{Length, Pauses, Phrasing};
    use momors_speech::{Accent, Utterance};

    #[derive(Debug, clap::Args)]
    pub struct Args {
        /// WAV の出力先。省略すると読みと句だけを表示する
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// 読み上げの速さ（0.5〜4）
        #[arg(long, default_value_t = Settings::default().speed)]
        speed: f32,

        /// 声の高さ（0.5〜2）
        #[arg(long, default_value_t = Settings::default().pitch)]
        pitch: f32,

        /// アクセントの決め方
        /// （momo: 句の切れ目も momo の推定。--accent-file が要る／nano: 句の切れ目も Koyori-TTS Nano の推定
        /// ／phrase: 句の切れ目は momo のマスあけ／flat: すべて平板）。
        /// 省略すると、--accent-file があれば momo、無ければ nano
        #[arg(long)]
        accent: Option<AccentArg>,

        /// momo のアクセントのモデル（.mba）
        #[arg(long, value_name = "FILE")]
        accent_file: Option<PathBuf>,

        /// 文の前の無音。無音の長さはどれもミリ秒（0〜960）か auto（合成モデルが決める）
        #[arg(long, value_name = "MS", default_value_t = Pauses::default().start)]
        start_pause: Length,

        /// 語の間（momo のマスあけ）の無音。0 でなければ、語ごとに句が切れてアクセントも変わる
        #[arg(long, value_name = "MS", default_value_t = Pauses::default().word)]
        word_pause: Length,

        /// 中黒（・）と斜線の後の無音
        #[arg(long, value_name = "MS", default_value_t = Pauses::default().dot)]
        dot_pause: Length,

        /// かぎ括弧と引用符の前後の無音
        #[arg(long, value_name = "MS", default_value_t = Pauses::default().quote)]
        quote_pause: Length,

        /// 丸括弧などの括弧の前後の無音
        #[arg(long, value_name = "MS", default_value_t = Pauses::default().bracket)]
        bracket_pause: Length,

        /// …・―・：・〜 などの記号の後の無音
        #[arg(long, value_name = "MS", default_value_t = Pauses::default().symbol)]
        symbol_pause: Length,

        /// 読点の後の無音
        #[arg(long, value_name = "MS", default_value_t = Pauses::default().comma)]
        comma_pause: Length,

        /// 文の後（。！？）の無音
        #[arg(long, value_name = "MS", default_value_t = Pauses::default().sentence)]
        sentence_pause: Length,

        /// ミリ秒で指定した無音を、読み上げの速さに合わせて伸び縮みさせない
        #[arg(
            long,
            value_name = "BOOL",
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            require_equals = true,
            default_missing_value = "true",
            default_value_t = !Pauses::default().follow_speed
        )]
        fixed_pauses: bool,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
    enum AccentArg {
        Momo,
        Nano,
        Phrase,
        Flat,
    }

    pub struct Voice<'a> {
        args: &'a Args,
        accent: AccentArg,
        model: Option<Model>,
        settings: Settings,
        pcm: Vec<i16>,
        failed: usize,
    }

    impl<'a> Voice<'a> {
        pub fn new(args: &'a Args) -> Result<Self, String> {
            let accent = args.accent.unwrap_or(match args.accent_file {
                Some(_) => AccentArg::Momo,
                None => AccentArg::Nano,
            });
            let model = match (accent, &args.accent_file) {
                (AccentArg::Momo, None) => {
                    return Err("--accent momo には --accent-file が要ります".into());
                }
                (AccentArg::Momo | AccentArg::Phrase, Some(path)) => {
                    Some(Model::load(path).map_err(|e| format!("{}: {e}", path.display()))?)
                }
                _ => None,
            };
            Ok(Self {
                args,
                accent,
                model,
                settings: Settings {
                    phrasing: match accent {
                        AccentArg::Momo | AccentArg::Nano => Phrasing::Estimated,
                        AccentArg::Phrase | AccentArg::Flat => Phrasing::Momo,
                    },
                    speed: args.speed,
                    pitch: args.pitch,
                    pauses: Pauses {
                        start: args.start_pause,
                        word: args.word_pause,
                        dot: args.dot_pause,
                        quote: args.quote_pause,
                        bracket: args.bracket_pause,
                        symbol: args.symbol_pause,
                        comma: args.comma_pause,
                        sentence: args.sentence_pause,
                        follow_speed: !args.fixed_pauses,
                    },
                },
                pcm: Vec::new(),
                failed: 0,
            })
        }

        pub fn speak(&mut self, mut utterance: Utterance) -> Result<(), String> {
            if self.args.output.is_none() {
                return Ok(());
            }
            if self.accent == AccentArg::Flat {
                for phrase in &mut utterance.phrases {
                    phrase.accent = Accent::Flat;
                }
            }
            // 合成できない文があっても、残りの文は読み上げる。
            match synthesize(&utterance, self.model.as_ref(), &self.settings, |p| {
                self.pcm.extend_from_slice(p);
                ControlFlow::Continue(())
            }) {
                Ok(accents) => println!("  {}", accents.join(" / ")),
                Err(e @ (Error::Speed(_) | Error::Pitch(_))) => return Err(e.to_string()),
                Err(e) => {
                    eprintln!("{e}");
                    self.failed += 1;
                }
            }
            Ok(())
        }

        pub fn finish(self) -> Result<(), String> {
            let Some(path) = &self.args.output else {
                return Ok(());
            };
            std::fs::write(path, wav(&self.pcm)).map_err(|e| format!("{}: {e}", path.display()))?;
            println!(
                "{}（{:.2} 秒）",
                path.display(),
                self.pcm.len() as f64 / f64::from(SAMPLE_RATE)
            );
            if self.failed > 0 {
                return Err(format!("{} 文を読めませんでした", self.failed));
            }
            Ok(())
        }
    }

    /// 16 ビット・モノラルの WAV。
    fn wav(pcm: &[i16]) -> Vec<u8> {
        let bytes = (pcm.len() * 2) as u32;
        let mut out = Vec::with_capacity(44 + pcm.len() * 2);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + bytes).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&[1, 0, 1, 0]); // PCM・1 チャンネル
        out.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
        out.extend_from_slice(&(SAMPLE_RATE * 2).to_le_bytes());
        out.extend_from_slice(&[2, 0, 16, 0]); // 1 標本 2 バイト・16 ビット
        out.extend_from_slice(b"data");
        out.extend_from_slice(&bytes.to_le_bytes());
        for sample in pcm {
            out.extend_from_slice(&sample.to_le_bytes());
        }
        out
    }
}
