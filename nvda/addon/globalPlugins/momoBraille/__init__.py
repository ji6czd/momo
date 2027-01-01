# ruff: noqa: N999 -- NVDA のアドオンの名前は lowerCamelCase にする慣例
# momoBraille: 点字ディスプレイ出力の点訳を momo（momors_py）で行う NVDA アドオン。
#
# NVDA には点訳エンジンを差し替える公開 API が無く、出力の点訳はすべて
# louisHelper.translate を通る（braille の Region.update から呼ばれる）。この関数を包み、
# 出力テーブルにこのアドオンの「日本語（momo）」（momo-ja.utb）か「日本語（momo・無変換）」
# （momo-ja-no-conversion.utb）が選ばれているときだけ momo で点訳する。ほかのテーブルでは
# 元の関数をそのまま呼ぶ（日本語版の kuraji も動く）。
# この 2 つの .utb は liblouis が表の情報を読むためだけの名目上の表。

import os
import sys

import braille
import brailleTables
import config
import globalPluginHandler
import globalVars
import louisHelper
import wx
from gui import guiHelper
from gui.message import MessageDialog
from gui.settingsDialogs import NVDASettingsDialog, SettingsPanel
from logHandler import log

from .engine import MODELS, MomoEngine

TABLE = "momo-ja.utb"
"""このアドオンが登録する出力テーブル（manifest.ini の [brailleTables]）。"""

TABLE_NO_CONVERSION = "momo-ja-no-conversion.utb"
"""同じく、いつも無変換（英数字と記号はコンピューター点字）で点訳する出力テーブル。"""

_NVDAJP_TABLE = "ja-jp-comp6.utb"
"""日本語版の NVDA だけが登録する出力テーブル。日本語版かどうかを見分けるのに使う。"""

CONFIG_SECTION = "momoBraille"

config.conf.spec[CONFIG_SECTION] = {
    # small は 0.15 まであったモデル。設定に残っていても読めるようにし、medium に読み替える。
    "model": f"option({', '.join(repr(m) for m in (*MODELS, 'small'))}, default='large')",
    "customDict": "string(default='')",
}

_LIB_DIR = os.path.join(os.path.dirname(__file__), "_lib")

_MODEL_LABELS = {
    "large": "標準（large）",
    "medium": "中（medium。標準の重みを枝刈りした小さい版）",
}

_plugin: "GlobalPlugin | None" = None


def _importMomors():
    """同梱の momors_py を読み込む。探す場所はこのときだけ足す。"""
    sys.path.insert(0, _LIB_DIR)
    try:
        import momors_py
    finally:
        sys.path.remove(_LIB_DIR)
    return momors_py


def _isMomoTable(fileName: str | None) -> bool:
    return bool(fileName) and fileName.casefold() in (TABLE, TABLE_NO_CONVERSION)


def _isJapaneseNvda() -> bool:
    """日本語版の NVDA か。"""
    try:
        brailleTables.getTable(_NVDAJP_TABLE)
    except LookupError:
        return False
    return True


def _usesNoConversion(fileName: str) -> bool:
    """momo の表 ``fileName`` で、無変換で点訳するか。

    日本語版では「日本語（momo）」のままでも、点字設定の「コンピューター点字(NABCC)を使用」が
    オンなら無変換にする（日本語版の kuraji と同じ）。この設定（``expandAtCursor``）は、本家では
    「カーソル位置の単語をコンピューター点字に展開」で意味が違い、既定でオンなので、見ない。
    """
    if fileName.casefold() == TABLE_NO_CONVERSION:
        return True
    return config.conf["braille"]["expandAtCursor"] and _isJapaneseNvda()


def _fallbackTable() -> str:
    """momo が点訳できなかったときに使う liblouis の表（NVDA の言語の既定表）。"""
    table = brailleTables.getDefaultTableForCurLang(brailleTables.TableType.OUTPUT)
    return brailleTables.DEFAULT_TABLE if _isMomoTable(table) else table


def _invalidateCachedFocusAncestors() -> None:
    try:
        from braille.regions.focus import invalidateCachedFocusAncestors  # 2026.3 以降
    except ImportError:
        from braille import invalidateCachedFocusAncestors
    invalidateCachedFocusAncestors(0)


def _refreshDisplay() -> None:
    """momo の表を選んでいれば、点字の表示を作り直す（点訳し直す）。"""
    handler = braille.handler
    if handler is None or not _isMomoTable(handler.table.fileName):
        return
    try:
        _invalidateCachedFocusAncestors()
        handler.initialDisplay()
    except Exception:  # noqa: BLE001 -- 表示の作り直しは次のフォーカス移動でも起きる
        log.debugWarning(
            "momoBraille: could not refresh the braille display", exc_info=True
        )


def _currentSettings() -> tuple[str, str]:
    conf = config.conf[CONFIG_SECTION]
    model = "medium" if conf["model"] == "small" else conf["model"]
    return model, conf["customDict"].strip()


class GlobalPlugin(globalPluginHandler.GlobalPlugin):
    def __init__(self):
        super().__init__()
        global _plugin
        self._momors = None
        self._engine: MomoEngine | None = None
        self._engineSettings: tuple[str, str] | None = None
        self._failedSettings: tuple[str, str] | None = None
        self._loggedErrors: set[str] = set()
        self._original = None
        self._hook = None
        try:
            self._momors = _importMomors()
        except Exception:  # noqa: BLE001 -- 読み込めなければ NVDA 標準の点訳のままにする
            log.exception(
                "momoBraille: could not load momors_py; braille output is left to liblouis"
            )
            return
        self._original = louisHelper.translate
        self._hook = self._translate
        louisHelper.translate = self._hook
        _plugin = self
        if not globalVars.appArgs.secure:
            NVDASettingsDialog.categoryClasses.append(MomoSettingsPanel)
        config.post_configProfileSwitch.register(self._onProfileSwitch)
        # このアドオンより先に（liblouis で）点訳された表示を作り直す。
        wx.CallAfter(_refreshDisplay)

    def terminate(self):
        global _plugin
        try:
            if self._hook is not None:
                config.post_configProfileSwitch.unregister(self._onProfileSwitch)
                if MomoSettingsPanel in NVDASettingsDialog.categoryClasses:
                    NVDASettingsDialog.categoryClasses.remove(MomoSettingsPanel)
                if louisHelper.translate is self._hook:
                    louisHelper.translate = self._original
                else:
                    log.warning(
                        "momoBraille: louisHelper.translate was replaced by someone else; not restoring"
                    )
            self._hook = self._original = self._engine = None
            if _plugin is self:
                _plugin = None
        finally:
            super().terminate()

    # ------------------------------------------------------------
    # 点訳
    # ------------------------------------------------------------

    def _translate(self, tableList, inbuf, typeform=None, cursorPos=None, mode=0):
        """louisHelper.translate の代わり。momo の表のときだけ momo で点訳する。"""
        if not tableList or not _isMomoTable(tableList[0]):
            return self._original(
                tableList, inbuf, typeform=typeform, cursorPos=cursorPos, mode=mode
            )
        try:
            engine = self._getEngine()
            if engine is not None:
                return engine.translate(
                    inbuf, cursorPos, noConversion=_usesNoConversion(tableList[0])
                )
        except Exception as e:  # noqa: BLE001 -- 点字の更新に例外を漏らさず liblouis で点訳する
            self._logError(e)
        fallback = [_fallbackTable(), *tableList[1:]]
        return self._original(
            fallback, inbuf, typeform=typeform, cursorPos=cursorPos, mode=mode
        )

    def _logError(self, error: Exception) -> None:
        """同じ種類の失敗は 1 回だけ記録する（行が変わるたびにログが埋まらないように）。"""
        key = f"{type(error).__name__}: {error}"
        if key in self._loggedErrors:
            return
        self._loggedErrors.add(key)
        log.error(
            "momoBraille: momo could not translate; falling back to liblouis",
            exc_info=True,
        )

    def buildEngine(self, settings: tuple[str, str]) -> MomoEngine:
        model, customDict = settings
        if customDict and not os.path.isfile(customDict):
            raise FileNotFoundError(f"カスタム辞書がありません: {customDict}")
        return MomoEngine(self._momors, model, customDict)

    def useEngine(self, engine: MomoEngine, settings: tuple[str, str]) -> None:
        self._engine, self._engineSettings, self._failedSettings = (
            engine,
            settings,
            None,
        )
        self._loggedErrors.clear()

    def _getEngine(self) -> MomoEngine | None:
        """設定に合うエンジンを返す。最初に momo で点訳するときに読み込む。

        読み込みに失敗した設定のままなら ``None``（行が変わるたびに読み直したり、
        ログに記録し直したりしない。失敗はその設定で最初に読み込んだときに記録済み）。
        """
        settings = _currentSettings()
        if self._engine is not None and self._engineSettings == settings:
            return self._engine
        if self._failedSettings == settings:
            return None
        try:
            engine = self.buildEngine(settings)
        except Exception:
            self._failedSettings = settings
            raise
        self.useEngine(engine, settings)
        return engine

    def _onProfileSwitch(self, prevConf=None):
        wx.CallAfter(_refreshDisplay)


class MomoSettingsPanel(SettingsPanel):
    """NVDA の設定の「momo 点訳」。"""

    title = "momo 点訳"

    def makeSettings(self, settingsSizer):
        helper = guiHelper.BoxSizerHelper(self, sizer=settingsSizer)
        model, customDict = _currentSettings()
        self._newEngine = None

        self.modelChoice = helper.addLabeledControl(
            "読みのモデル(&M):",
            wx.Choice,
            choices=[_MODEL_LABELS[m] for m in MODELS],
        )
        self.modelChoice.SetSelection(MODELS.index(model) if model in MODELS else 0)

        self.customDictEdit = helper.addLabeledControl(
            "カスタム辞書（TSV。空欄なら使わない）(&D):",
            wx.TextCtrl,
        )
        self.customDictEdit.SetValue(customDict)
        browseButton = helper.addItem(
            wx.Button(self, label="カスタム辞書を選ぶ(&B)...")
        )
        browseButton.Bind(wx.EVT_BUTTON, self._onBrowse)

        helper.addItem(
            wx.StaticText(
                self,
                label="点字設定の出力テーブルで「日本語（momo）」を選んだときに、momo で点訳します。\n"
                "「日本語（momo・無変換）」なら、英数字と記号をコンピューター点字(NABCC)で書きます。",
            ),
        )

    def _onBrowse(self, evt):
        current = self.customDictEdit.GetValue().strip()
        with wx.FileDialog(
            self,
            message="カスタム辞書を選ぶ",
            defaultDir=os.path.dirname(current) if current else "",
            wildcard="TSV ファイル (*.tsv)|*.tsv|すべてのファイル (*.*)|*.*",
            style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST,
        ) as dialog:
            if dialog.ShowModal() == wx.ID_OK:
                self.customDictEdit.SetValue(dialog.GetPath())

    def _settings(self) -> tuple[str, str]:
        return MODELS[
            self.modelChoice.GetSelection()
        ], self.customDictEdit.GetValue().strip()

    def isValid(self) -> bool:
        # 設定を変えたら、ここで読み込んでみる。失敗したら知らせて、保存させない。
        self._newEngine = None
        settings = self._settings()
        if _plugin is not None and settings != _currentSettings():
            try:
                self._newEngine = _plugin.buildEngine(settings)
            except Exception as e:  # noqa: BLE001 -- 読み込めない理由をそのまま利用者に見せる
                log.debugWarning(
                    "momoBraille: could not load momo with new settings", exc_info=True
                )
                MessageDialog.alert(
                    f"momo を読み込めませんでした。\n{e}",
                    caption="momo 点訳",
                    parent=self,
                )
                return False
        return super().isValid()

    def onSave(self):
        settings = self._settings()
        if settings == _currentSettings():
            return
        conf = config.conf[CONFIG_SECTION]
        conf["model"], conf["customDict"] = settings
        if _plugin is not None and self._newEngine is not None:
            _plugin.useEngine(self._newEngine, settings)
        self._newEngine = None
        wx.CallAfter(_refreshDisplay)
