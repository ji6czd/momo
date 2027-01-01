//! レジストリへの登録。

use std::ffi::OsString;
use std::os::windows::ffi::OsStringExt;
use std::path::PathBuf;

use windows::Win32::Foundation::{ERROR_FILE_NOT_FOUND, HMODULE};
use windows::Win32::System::LibraryLoader::{
    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
    GetModuleFileNameW, GetModuleHandleExW,
};
use windows::Win32::System::Registry::{
    HKEY, HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE, REG_SZ, RegDeleteTreeW, RegSetKeyValueW,
};
use windows_core::{Error, HSTRING, PCWSTR, Result};

use crate::{CLSID, model};

pub const VOICE_NAME: &str = "Momo Koyori";
/// 音声トークンの中の、モデルの名前。絶対パスにすると、そのファイルを使う。
pub const MODEL_FILE: &str = "ModelFile";
const TOKEN: &str = r"SOFTWARE\Microsoft\Speech\Voices\Tokens\MomoKoyori";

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
    if model::candidates(model::DEFAULT).is_empty() {
        return Err(Error::new(
            ERROR_FILE_NOT_FOUND.to_hresult(),
            "MOMO のモデルが見つかりません",
        ));
    }
    for (key, name, value) in values(&dll.to_string_lossy()) {
        set(scope.root(), &key, name, &value)?;
    }
    Ok(())
}

/// 登録する値（キー、名前、値）。インストーラの `momo-installer/main.wxs` も同じ値を書く。
fn values(dll: &str) -> Vec<(String, &'static str, String)> {
    let class = class_key();
    let server = format!(r"{class}\InprocServer32");
    let attributes = format!(r"{TOKEN}\Attributes");
    [
        (&*class, "", "Momo Koyori SAPI 5 engine"),
        (&server, "", dll),
        (&server, "ThreadingModel", "Both"),
        (TOKEN, "", "Momo Koyori - Japanese"),
        // 411 は日本語の LANGID。その言語での表示名になる。
        (TOKEN, "411", "Momo Koyori - 日本語"),
        (TOKEN, "CLSID", &format!("{{{CLSID:?}}}")),
        (TOKEN, MODEL_FILE, model::DEFAULT),
        (&attributes, "Name", VOICE_NAME),
        (&attributes, "Vendor", "Momo"),
        (&attributes, "Language", "411"),
        (&attributes, "Gender", "Female"),
        (&attributes, "Age", "Adult"),
    ]
    .map(|(key, name, value)| (key.to_owned(), name, value.to_owned()))
    .into()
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
pub fn module_path() -> Result<PathBuf> {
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
    Ok(OsString::from_wide(&path[..len]).into())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// インストーラは DLL を呼ばずに値を書くので、ここの登録とずれていないことを確かめる。
    #[test]
    fn the_installer_writes_the_same_values() {
        let wxs = include_str!("../../../../momo-installer/main.wxs");
        let component = wxs.split("<Component Id='MomoKoyori'").nth(1).unwrap();
        let component = component.split("</Component>").next().unwrap();
        let attribute = |line: &str, name: &str| {
            let rest = line.split(&format!(" {name}='")).nth(1)?;
            Some(rest.split('\'').next().unwrap().to_owned())
        };
        let mut written: Vec<_> = component
            .lines()
            .filter(|line| line.contains("<RegistryValue Root='HKLM' Type='string'"))
            .map(|line| {
                let name = attribute(line, "Name").unwrap_or_default();
                (
                    attribute(line, "Key").unwrap(),
                    name,
                    attribute(line, "Value").unwrap(),
                )
            })
            .collect();
        let mut expected: Vec<_> = values("[#MomorsSapiDll]")
            .into_iter()
            .map(|(key, name, value)| (key, name.to_owned(), value))
            .collect();
        written.sort();
        expected.sort();
        assert_eq!(written, expected);
    }
}
