//! momo と Koyori-TTS Nano で読み上げる、SAPI 5 の音声。
//!
//! `regsvr32 momors_sapi.dll` で登録する（管理者権限が要る）。自分のユーザーだけに登録するときは
//! `regsvr32 /n /i:user momors_sapi.dll`。モデルは環境変数 `MOMO_DATASET_DIR` の
//! フォルダー、無ければこの DLL から見た `..\data`、次にインストール済みの MOMO のものを使う。
//! MOMO のインストーラは DLL を呼ばず、同じ値を自分で書く（`momo-installer/main.wxs`）。
//!
//! スクリーンリーダーの中で動くので、失敗してもプロセスを巻き込まないこと。
#![cfg(all(windows, feature = "koyori"))]
// COM の決まった名前の関数を公開すると、リンカーが PRIVATE にするよう勧めてくる（害はない）。
#![allow(linker_messages)]

mod engine;
mod model;
pub mod register;
mod text;

use std::ffi::c_void;

use windows::Win32::Foundation::{
    CLASS_E_CLASSNOTAVAILABLE, CLASS_E_NOAGGREGATION, E_POINTER, S_FALSE,
};
use windows::Win32::System::Com::{IClassFactory, IClassFactory_Impl};
use windows_core::{BOOL, GUID, HRESULT, IUnknown, Interface, PCWSTR, Ref, Result, implement};

/// この音声エンジンの CLSID。
pub const CLSID: GUID = GUID::from_u128(0x7c5a3b1e_92d4_4f0b_a6c8_3e1d5f7b9a24);

#[implement(IClassFactory)]
struct Factory;

impl IClassFactory_Impl for Factory_Impl {
    fn CreateInstance(
        &self,
        outer: Ref<IUnknown>,
        iid: *const GUID,
        object: *mut *mut c_void,
    ) -> Result<()> {
        if object.is_null() {
            return Err(E_POINTER.into());
        }
        // SAFETY: COM の決まりで、object は書き込める場所を指す。
        unsafe { *object = std::ptr::null_mut() };
        if !outer.is_null() {
            return Err(CLASS_E_NOAGGREGATION.into());
        }
        let engine: IUnknown = engine::Engine::default().into();
        // SAFETY: iid と object は呼び出し元が用意した有効なポインタ。
        unsafe { engine.query(iid, object) }.ok()
    }

    fn LockServer(&self, _lock: BOOL) -> Result<()> {
        Ok(())
    }
}

/// # Safety
/// COM から呼ばれる。ポインタは COM の決まりどおり有効であること。
#[unsafe(no_mangle)]
pub unsafe extern "system" fn DllGetClassObject(
    clsid: *const GUID,
    iid: *const GUID,
    object: *mut *mut c_void,
) -> HRESULT {
    if clsid.is_null() || iid.is_null() || object.is_null() {
        return E_POINTER;
    }
    // SAFETY: 上で確かめた、呼び出し元のポインタ。
    unsafe {
        *object = std::ptr::null_mut();
        if *clsid != CLSID {
            return CLASS_E_CLASSNOTAVAILABLE;
        }
        IClassFactory::from(Factory).query(iid, object)
    }
}

/// 読み込んだモデルを使い回すので、プロセスが終わるまで外さない。
#[unsafe(no_mangle)]
pub extern "system" fn DllCanUnloadNow() -> HRESULT {
    S_FALSE
}

#[unsafe(no_mangle)]
pub extern "system" fn DllRegisterServer() -> HRESULT {
    register::register(register::Scope::Machine).into()
}

#[unsafe(no_mangle)]
pub extern "system" fn DllUnregisterServer() -> HRESULT {
    register::unregister(register::Scope::Machine).into()
}

/// `regsvr32 /n /i:user` から呼ばれる。
///
/// # Safety
/// `command` は空か、NUL で終わる文字列であること。
#[unsafe(no_mangle)]
pub unsafe extern "system" fn DllInstall(install: BOOL, command: PCWSTR) -> HRESULT {
    // SAFETY: 呼び出し元の約束どおり。
    let user = !command.is_null()
        && unsafe { command.to_string() }.is_ok_and(|c| c.eq_ignore_ascii_case("user"));
    let scope = if user {
        register::Scope::User
    } else {
        register::Scope::Machine
    };
    if install.as_bool() {
        register::register(scope).into()
    } else {
        register::unregister(scope).into()
    }
}
