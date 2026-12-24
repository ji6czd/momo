import sys
import argparse
from importlib.metadata import version

from .trainer import create_data, train


def main():
    parser = argparse.ArgumentParser(prog="trainer", description="Momo Py: 学習ツール")
    subparsers = parser.add_subparsers(dest="command")
    parser.add_argument(
        "-v", "--version", action="version", version=f"Momo {version('momo-train')}"
    )

    # momo-train は学習ツール。推論（predict）と診断（trace / label）は Rust 版
    # （`momo` コマンドと `momo-inspect`）へ移行した。ここには学習系の
    # createdata / train のみを置く。

    create_data_parser = subparsers.add_parser("createdata")
    create_data_parser.add_argument("--raw", required=True)
    create_data_parser.add_argument(
        "--name-dict",
        dest="name_dict",
        default=None,
        help="{…} マークから抽出した人名辞書の出力先（省略時は出力TSVと同じディレクトリの person_name_dic.tsv）",
    )

    trainer_parser = subparsers.add_parser("train")
    trainer_parser.add_argument("--tsv", required=True)
    trainer_parser.add_argument(
        "--model",
        help="学習済みモデルのファイルパス（デフォルトはtsvファイル名に基づく）",
    )
    trainer_parser.add_argument(
        "--window",
        type=int,
        default=7,
        choices=[4, 5, 7],
        help="特徴量ウィンドウサイズ（4, 5, 7、デフォルト: 7）",
    )
    trainer_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="特徴量の抽出とモデルの初期化まで行い、学習はせずに終了する",
    )
    trainer_parser.add_argument(
        "--sgd",
        action="store_true",
        help="読みモデルに SGDClassifier(loss=hinge) を使用する（メモリ節約、精度やや低下）",
    )
    trainer_parser.add_argument(
        "--read-c",
        dest="read_c",
        type=float,
        default=None,
        help="読みモデル(LinearSVC)の C（小さいほど正則化が強く、重みが小さくなる）。"
        "省略時は窓ごとの既定（window=7/5 は 1.0、window=4 は 0.1）。--sgd とは併用できない",
    )
    trainer_parser.add_argument(
        "--read-tol",
        dest="read_tol",
        type=float,
        default=None,
        help="読みモデル(LinearSVC)の収束の判定 tol（小さいほど最適解に近づくが学習が長くなる）。"
        "省略時は 1e-4（どの窓も同じ）。--sgd とは併用できない",
    )
    trainer_parser.add_argument(
        "--far-context",
        dest="far_context",
        default="all",
        choices=["all", "kanji"],
        help="読みモデルに使う 3 字先・3 字前の特徴量（window=7 だけ）。all: すべて"
        "（既定）。kanji: 全部の字が漢字の単字・2 字組・3 字組だけ使い、字種と read_p3 は"
        "使わない。境界モデルには影響しない",
    )
    trainer_parser.add_argument(
        "--isolate-words",
        dest="isolate_words",
        type=int,
        default=0,
        metavar="N",
        help="読みが 1 通りで出現が N 回以下の漢字語について、周りの文字を隠した複製を"
        "読みモデルの学習に足す（window=7 だけ。元の例と重みを半分ずつ。既定は 0 で使わない）。"
        "境界モデルには影響しない",
    )
    trainer_parser.add_argument(
        "--jobs",
        type=int,
        default=4,
        help="読みモデルの One-vs-Rest 学習を並列実行するワーカ数（デフォルト: 4）",
    )
    trainer_parser.add_argument(
        "--name-dict",
        dest="name_dict",
        default=None,
        help="人名辞書ファイルのパス（省略時はTSVと同じディレクトリの person_name_dic.tsv を自動検出）",
    )
    trainer_parser.add_argument(
        "--boundary-algo",
        dest="boundary_algo",
        default="gbdt",
        choices=["sgd", "gbdt"],
        help="境界モデルのアルゴリズム（gbdt: LGBMClassifier+カテゴリカル特徴量、既定。"
        "実データでBOUNDARY不一致が線形比87%%減、.mbm/.mbmf書き出しにも対応済み。"
        "sgd: 旧SGDClassifier、比較用に残置）",
    )
    trainer_parser.add_argument(
        "--boundary-n-estimators",
        dest="boundary_n_estimators",
        type=int,
        default=300,
        help="境界モデル(gbdt)の木の本数（デフォルト: 300。導入時の初期実験値をそのまま"
        "使っており、コスト側の探索はされていない。速度と精度(recall_audit)のトレードオフを"
        "見るための実験用パラメータ）",
    )
    trainer_parser.add_argument(
        "--boundary-num-leaves",
        dest="boundary_num_leaves",
        type=int,
        default=31,
        help="境界モデル(gbdt)の1本あたりの葉の数（デフォルト: 31。LightGBMのライブラリ既定値の"
        "まま未調整。速度と精度のトレードオフを見るための実験用パラメータ）。"
        "参考: カテゴリカル列数は window=4で21列、window=5で28列、window=7で38列"
        "（葉31は分岐30個ぶんなので、window=4は列数に対して余裕があり、window=7は"
        "既に列数を下回っている）",
    )
    trainer_parser.add_argument(
        "--boundary-bin-sample",
        dest="boundary_bin_sample",
        type=int,
        default=None,
        help="境界モデル(gbdt)のカテゴリの区切りを作るのに使う行数。省略時は全行"
        "（LightGBM 既定の 20 万行の抜き取りは、乱数の種や行数で区切りが変わって"
        "境界の出力が揺れる）。比較用",
    )
    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return

    if args.command == "train" and args.sgd and args.read_c is not None:
        parser.error("--read-c は LinearSVC 用のため --sgd とは併用できません")
    if args.command == "train" and args.sgd and args.read_tol is not None:
        parser.error("--read-tol は LinearSVC 用のため --sgd とは併用できません")
    if args.command == "train" and args.far_context != "all" and args.window != 7:
        parser.error("--far-context は --window 7 のときだけ使えます")

    if args.command == "train" and args.isolate_words < 0:
        parser.error("--isolate-words は 0 以上で指定してください")
    if args.command == "train" and args.isolate_words and args.window != 7:
        parser.error("--isolate-words は --window 7 のときだけ使えます")

    if args.command == "createdata":
        out = args.raw.rsplit("_", 1)[0] + "_data.tsv"
        try:
            create_data(args.raw, out, name_dict_path=args.name_dict)
        except ValueError as e:
            print(f"\n❌ Error: {e}", file=sys.stderr)
            sys.exit(1)

    elif args.command == "train":
        train(
            tsvdata=args.tsv,
            model_file=args.model,
            window=args.window,
            dry_run=args.dry_run,
            use_svc=not args.sgd,
            n_jobs=args.jobs,
            read_c=args.read_c,
            read_tol=args.read_tol,
            far_context=args.far_context,
            isolate_words=args.isolate_words,
            name_dict=args.name_dict,
            boundary_algo=args.boundary_algo,
            boundary_n_estimators=args.boundary_n_estimators,
            boundary_num_leaves=args.boundary_num_leaves,
            boundary_bin_sample=args.boundary_bin_sample,
        )


if __name__ == "__main__":
    main()
