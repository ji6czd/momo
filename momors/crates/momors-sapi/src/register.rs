//! レジストリへの登録。

use std::path::{Path, PathBuf};

use windows::Win32::Foundation::{ERROR_FILE_NOT_FOUND, HMODULE};
use windows::Win32::System::LibraryLoader::{
    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
    GetModuleFileNameW, GetModuleHandleExW,
};
use windows::Win32::System::Registry::{
    HKEY, HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE, REG_SZ, RegDeleteTreeW, RegSetKeyValueW,
};
use windows_core::{Error, HSTRING, PCWSTR, Result};

use crate::CLSID;

pub const VOICE_NAME: &str = "Momo Koyori";
/// 音声トークンの中の、モデルファイルの場所。書き換えると別のモデルを使える。
pub const MODEL_FILE: &str = "ModelFile";
const TOKEN: &str = r"SOFTWARE\Microsoft\Speech\Voices\Tokens\MomoKoyori";
const MODEL_NAME: &str = "basic_data_7_compact.mbm";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    /// この PC のすべてのユーザー（管理者権限が要る）。
    Machine,
    /// 今のユーザーだけ。
    User,
}

impl Scope {
    fn root(self) -> HKEY {
        match self {
            Self::Machine => HKEY_LOCAL_MACHINE,
            Self::User => HKEY_CURRENT_USER,
        }
    }
}

pub fn register(scope: Scope) -> Result<()> {
    let dll = module_path()?;
    let model = installed_model().ok_or_else(|| {
        Error::new(
            ERROR_FILE_NOT_FOUND.to_hresult(),
            "MOMO のモデルが見つかりません",
        )
    })?;
    let class = class_key();
    let server = format!(r"{class}\InprocServer32");
    let attributes = format!(r"{TOKEN}\Attributes");
    let set = |key: &str, name: &str, value: &str| set(scope.root(), key, name, value);
    set(&class, "", "Momo Koyori SAPI 5 engine")?;
    set(&server, "", &dll)?;
    set(&server, "ThreadingModel", "Both")?;
    set(TOKEN, "", "Momo Koyori - Japanese")?;
    // 411 は日本語の LANGID。その言語での表示名になる。
    set(TOKEN, "411", "Momo Koyori - 日本語")?;
    set(TOKEN, "CLSID", &format!("{{{CLSID:?}}}"))?;
    set(TOKEN, MODEL_FILE, &model.to_string_lossy())?;
    set(&attributes, "Name", VOICE_NAME)?;
    set(&attributes, "Vendor", "Momo")?;
    set(&attributes, "Language", "411")?;
    set(&attributes, "Gender", "Female")?;
    set(&attributes, "Age", "Adult")
}

pub fn unregister(scope: Scope) -> Result<()> {
    delete(scope.root(), TOKEN)?;
    delete(scope.root(), &class_key())
}

fn class_key() -> String {
    format!(r"SOFTWARE\Classes\CLSID\{{{CLSID:?}}}")
}

fn set(root: HKEY, key: &str, name: &str, value: &str) -> Result<()> {
    let data: Vec<u16> = value.encode_utf16().chain([0]).collect();
    // SAFETY: data は NUL で終わり、長さはバイト数。
    unsafe {
        RegSetKeyValueW(
            root,
            &HSTRING::from(key),
            &HSTRING::from(name),
            REG_SZ.0,
            Some(data.as_ptr().cast()),
            (data.len() * 2) as u32,
        )
    }
    .ok()
}

fn delete(root: HKEY, key: &str) -> Result<()> {
    // SAFETY: 有効なキーと、NUL で終わる文字列。
    match unsafe { RegDeleteTreeW(root, &HSTRING::from(key)) } {
        ERROR_FILE_NOT_FOUND => Ok(()),
        other => other.ok(),
    }
}

/// この DLL の場所。
fn module_path() -> Result<String> {
    let mut module = HMODULE::default();
    // SAFETY: この DLL の中の番地を渡している。
    unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            PCWSTR(module_path as *const () as *const u16),
            &mut module,
        )?;
    }
    let mut path = vec![0u16; 32_768];
    // SAFETY: 大きさどおりの書き込み先。
    let len = unsafe { GetModuleFileNameW(Some(module), &mut path) } as usize;
    if len == 0 {
        return Err(Error::from_thread());
    }
    Ok(String::from_utf16_lossy(&path[..len]))
}

/// インストール済みの MOMO のモデル。既定の場所に無ければ、PATH にある `momo.exe` から探す。
pub fn installed_model() -> Option<PathBuf> {
    let program_files = ["ProgramW6432", "ProgramFiles"]
        .into_iter()
        .filter_map(std::env::var_os)
        .map(|dir| Path::new(&dir).join("Momo"));
    let path = std::env::var_os("PATH").unwrap_or_default();
    let on_path = std::env::split_paths(&path)
        .filter(|dir| dir.join("momo.exe").is_file())
        .filter_map(|dir| dir.parent().map(Path::to_path_buf));
    program_files
        .chain(on_path)
        .map(|root| root.join("data").join(MODEL_NAME))
        .find(|model| model.is_file())
}
