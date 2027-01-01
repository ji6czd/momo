"""グローバルプラグイン（__init__.py）のフックを、NVDA のモジュールの代役を立てて試す。

NVDA の中でしか動かない部分（設定パネルの画面など）は試さない。確かめるのは
louisHelper.translate の振り分け・momo が失敗したときの代わりの点訳・設定の読み直し・後始末。
"""

import importlib
import sys
import types
from enum import Enum, auto

import pytest
from conftest import PLUGIN_DIR

MOMO = "momo-ja.utb"
NO_CONVERSION = "momo-ja-no-conversion.utb"
PATTERNS = "braille-patterns.cti"


class _Log:
    def __init__(self):
        self.records = []

    def __getattr__(self, level):
        return lambda msg, *a, **k: self.records.append((level, msg))


class _ExtensionPoint:
    def __init__(self):
        self.handlers = []

    def register(self, handler):
        self.handlers.append(handler)

    def unregister(self, handler):
        self.handlers.remove(handler)

    def notify(self, **kwargs):
        for handler in list(self.handlers):
            handler(**kwargs)


class _Conf(dict):
    spec: dict


class _TableType(Enum):
    INPUT = auto()
    OUTPUT = auto()


@pytest.fixture
def nvda(monkeypatch):
    """NVDA のモジュールの代役を sys.modules に入れ、プラグインを読み込み直す。"""
    ns = types.SimpleNamespace()
    ns.log = _Log()
    ns.originalCalls = []
    ns.displays = 0
    ns.defaultTable = "ja-jp-comp6.utb"
    # 登録済みの表。ja-jp-comp6.utb があれば日本語版の NVDA
    ns.tables = {"ja-jp-comp6.utb", "ja-kantenji.utb", MOMO, NO_CONVERSION}

    def getTable(fileName):
        if fileName not in ns.tables:
            raise KeyError(fileName)
        return types.SimpleNamespace(fileName=fileName)

    def originalTranslate(tableList, inbuf, typeform=None, cursorPos=None, mode=0):
        ns.originalCalls.append(list(tableList))
        return (
            [1] * len(inbuf),
            list(range(len(inbuf))),
            list(range(len(inbuf))),
            cursorPos,
        )

    def module(name, **attrs):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    handler = types.SimpleNamespace(
        table=types.SimpleNamespace(fileName=MOMO),
        initialDisplay=lambda: setattr(ns, "displays", ns.displays + 1),
    )
    ns.handler = handler
    module("braille", handler=handler)
    module("braille.regions")
    module("braille.regions.focus", invalidateCachedFocusAncestors=lambda index: None)
    module(
        "brailleTables",
        TableType=_TableType,
        DEFAULT_TABLE="en-ueb-g1.ctb",
        getDefaultTableForCurLang=lambda tableType: ns.defaultTable,
        getTable=getTable,
    )
    ns.conf = _Conf(
        momoBraille={"model": "large", "customDict": ""},
        braille={"expandAtCursor": False},
    )
    ns.conf.spec = {}
    ns.profileSwitch = _ExtensionPoint()
    module("config", conf=ns.conf, post_configProfileSwitch=ns.profileSwitch)
    module(
        "globalPluginHandler",
        GlobalPlugin=type(
            "GlobalPlugin",
            (),
            {"__init__": lambda self: None, "terminate": lambda self: None},
        ),
    )
    module("globalVars", appArgs=types.SimpleNamespace(secure=False))
    ns.louisHelper = module("louisHelper", translate=originalTranslate)
    ns.originalTranslate = originalTranslate
    module("wx", CallAfter=lambda func, *a, **k: func(*a, **k))
    ns.categoryClasses = []
    gui = module("gui")
    gui.guiHelper = module("gui.guiHelper")
    gui.message = module("gui.message", MessageDialog=object)
    gui.settingsDialogs = module(
        "gui.settingsDialogs",
        NVDASettingsDialog=types.SimpleNamespace(categoryClasses=ns.categoryClasses),
        SettingsPanel=type("SettingsPanel", (), {"isValid": lambda self: True}),
    )
    module("logHandler", log=ns.log)

    monkeypatch.syspath_prepend(str(PLUGIN_DIR.parent))
    monkeypatch.delitem(sys.modules, "momoBraille", raising=False)
    monkeypatch.delitem(sys.modules, "momoBraille.engine", raising=False)
    ns.module = importlib.import_module("momoBraille")
    ns.plugin = ns.module.GlobalPlugin()
    yield ns
    ns.plugin.terminate()


def test_hook_is_installed(nvda):
    assert nvda.louisHelper.translate is nvda.plugin._hook
    assert nvda.module.MomoSettingsPanel in nvda.categoryClasses
    assert "momoBraille" in nvda.conf.spec
    assert nvda.displays == 1, "読み込んだら表示を作り直す"


def test_other_tables_go_to_the_original(nvda):
    result = nvda.louisHelper.translate(
        ["ja-jp-comp6.utb", PATTERNS], "吾輩は猫である", cursorPos=2
    )
    assert nvda.originalCalls == [["ja-jp-comp6.utb", PATTERNS]]
    assert result[3] == 2
    assert nvda.plugin._engine is None, "momo の表を選ぶまで読み込まない"


def test_momo_table_uses_momo(nvda):
    cells, brailleToRaw, rawToBraille, cursor = nvda.louisHelper.translate(
        [MOMO, PATTERNS], "吾輩は猫である", cursorPos=0
    )
    assert "".join(chr(0x2800 + c) for c in cells) == "⠄⠐⠡⠥⠃⠄⠀⠏⠪⠐⠟⠀⠁⠙"
    assert len(rawToBraille) == 7 and len(brailleToRaw) == len(cells) and cursor == 0
    assert nvda.originalCalls == []
    engine = nvda.plugin._engine
    nvda.louisHelper.translate([MOMO.upper(), PATTERNS], "猫", cursorPos=None)
    assert nvda.plugin._engine is engine, "同じ設定なら読み直さない"


@pytest.mark.parametrize(
    ("table", "japaneseNvda", "expandAtCursor", "noConversion"),
    [
        # 日本語版の「日本語（momo）」は「コンピューター点字(NABCC)を使用」に従う
        (MOMO, True, False, False),
        (MOMO, True, True, True),
        (MOMO.upper(), True, True, True),
        # 本家では同じ設定の意味が違い、既定でオンなので、見ない
        (MOMO, False, False, False),
        (MOMO, False, True, False),
        # 「日本語（momo・無変換）」はいつも無変換
        (NO_CONVERSION, True, False, True),
        (NO_CONVERSION, True, True, True),
        (NO_CONVERSION, False, False, True),
        (NO_CONVERSION, False, True, True),
        (NO_CONVERSION.upper(), False, False, True),
    ],
)
def test_no_conversion(nvda, table, japaneseNvda, expandAtCursor, noConversion):
    if not japaneseNvda:
        nvda.tables.remove("ja-jp-comp6.utb")
    nvda.conf["braille"]["expandAtCursor"] = expandAtCursor
    cells, _, _, cursor = nvda.louisHelper.translate([table, PATTERNS], "OK")
    braille = "".join(chr(0x2800 + c) for c in cells)
    assert braille == ("⡕⡅" if noConversion else "⠠⠠⠕⠅")
    assert cursor is None
    assert nvda.originalCalls == []


def test_toggling_nabcc_keeps_engine(nvda):
    """NABCC の切り替えはすぐ効き、モデルを読み直さない。"""
    results = []
    engines = set()
    for checked in (False, True, False):
        nvda.conf["braille"]["expandAtCursor"] = checked
        results.append(nvda.louisHelper.translate([MOMO, PATTERNS], "OK")[0])
        engines.add(nvda.plugin._engine)
    assert results[0] == results[2] != results[1]
    assert len(engines) == 1


def test_settings_change_reloads_engine(nvda):
    nvda.louisHelper.translate([MOMO, PATTERNS], "猫")
    assert nvda.plugin._engine.model == "large"
    nvda.conf["momoBraille"]["model"] = "medium"
    nvda.louisHelper.translate([MOMO, PATTERNS], "猫")
    assert nvda.plugin._engine.model == "medium"


def test_removed_small_model_uses_medium(nvda):
    """0.15 まであった small が設定に残っていても、medium で点訳する。"""
    nvda.conf["momoBraille"]["model"] = "small"
    nvda.louisHelper.translate([MOMO, PATTERNS], "猫")
    assert nvda.plugin._engine.model == "medium"
    assert nvda.originalCalls == []


@pytest.mark.parametrize("table", [MOMO, NO_CONVERSION])
def test_failure_falls_back_to_liblouis_and_logs_once(nvda, monkeypatch, table):
    builds = []
    build = nvda.plugin.buildEngine
    monkeypatch.setattr(
        nvda.plugin, "buildEngine", lambda s: builds.append(s) or build(s)
    )
    nvda.conf["momoBraille"]["customDict"] = "Z:/no/such/dict.tsv"
    for text in ("吾輩は猫である", "猫"):
        cells, _, _, _ = nvda.louisHelper.translate([table, PATTERNS], text)
        assert cells == [1] * len(text)
    assert nvda.originalCalls == [[nvda.defaultTable, PATTERNS]] * 2
    assert len(builds) == 1, "失敗した設定のまま読み直さない"
    assert [level for level, _ in nvda.log.records].count("error") == 1


@pytest.mark.parametrize("table", [MOMO, NO_CONVERSION])
def test_fallback_avoids_momo_as_default(nvda, table):
    nvda.defaultTable = table
    assert nvda.module._fallbackTable() == "en-ueb-g1.ctb"


def test_profile_switch_refreshes_display(nvda):
    before = nvda.displays
    nvda.profileSwitch.notify(prevConf=None)
    assert nvda.displays == before + 1
    nvda.handler.table.fileName = NO_CONVERSION
    nvda.profileSwitch.notify(prevConf=None)
    assert nvda.displays == before + 2
    nvda.handler.table.fileName = "ja-jp-comp6.utb"
    nvda.profileSwitch.notify(prevConf=None)
    assert nvda.displays == before + 2, "momo の表でなければ作り直さない"


def test_terminate_restores(nvda):
    nvda.plugin.terminate()
    assert nvda.louisHelper.translate is nvda.originalTranslate
    assert nvda.categoryClasses == []
    assert nvda.profileSwitch.handlers == []


def test_terminate_keeps_a_later_hook(nvda):
    """ほかのアドオンが後から包んだら、それを外さない。"""

    def later(*a, **k):
        return None

    nvda.louisHelper.translate = later
    nvda.plugin.terminate()
    assert nvda.louisHelper.translate is later
    assert any(level == "warning" for level, _ in nvda.log.records)
