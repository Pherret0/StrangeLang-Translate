use serde::Deserialize;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use tauri::{Emitter, Manager};
use uuid::Uuid;

#[cfg(windows)]
use std::os::windows::io::AsRawHandle;
#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x08000000;

struct SidecarState {
    child: Mutex<Option<Child>>,
    #[cfg(windows)]
    job: Mutex<Option<isize>>,
}

impl SidecarState {
    fn shutdown(&self) {
        if let Ok(mut guard) = self.child.lock() {
            if let Some(mut c) = guard.take() {
                let _ = c.kill();
                let _ = c.wait();
            }
        }
        #[cfg(windows)]
        if let Ok(mut jguard) = self.job.lock() {
            if let Some(h) = jguard.take() {
                unsafe {
                    windows_sys::Win32::Foundation::CloseHandle(h as _);
                }
            }
        }
    }
}

#[cfg(windows)]
fn attach_kill_on_close_job(child: &Child) -> Option<isize> {
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };
    unsafe {
        let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        if job.is_null() {
            return None;
        }
        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let ok = SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            &info as *const _ as *const _,
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        );
        if ok == 0 {
            windows_sys::Win32::Foundation::CloseHandle(job);
            return None;
        }
        let proc_handle = child.as_raw_handle();
        let assigned = AssignProcessToJobObject(job, proc_handle as _);
        if assigned == 0 {
            windows_sys::Win32::Foundation::CloseHandle(job);
            return None;
        }
        Some(job as isize)
    }
}

#[derive(Deserialize)]
struct ReadyHandshake {
    port: u16,
}

#[derive(Deserialize)]
struct StartupProgressEvent {
    event: String,
    percent: u8,
    message: String,
}

fn send_startup_progress(app: &tauri::AppHandle, percent: u8, message: &str) {
    if let Some(win) = app.get_webview_window("main") {
        let js = format!(
            "window.__SL_STARTUP_PROGRESS__ && window.__SL_STARTUP_PROGRESS__({}, {});",
            percent,
            serde_json::to_string(message).unwrap_or_else(|_| "\"Starting…\"".into())
        );
        let _ = win.eval(&js);
    }
}

#[tauri::command]
fn open_external_url(url: String) -> Result<(), String> {
    let trimmed = url.trim();
    if !trimmed.starts_with("https://") {
        return Err("Only https:// URLs may be opened externally.".into());
    }
    if !trimmed.bytes().all(|b| {
        b.is_ascii_graphic()
            && !matches!(b, b'"' | b'\'' | b'&' | b'|' | b'<' | b'>' | b'^' | b'$' | b'`')
    }) {
        return Err("URL contains unsupported characters.".into());
    }
    #[cfg(target_os = "windows")]
    {
        Command::new("rundll32.exe")
            .args(["url.dll,FileProtocolHandler", trimmed])
            .creation_flags(CREATE_NO_WINDOW)
            .spawn()
            .map_err(|e| format!("Failed to open browser: {e}"))?;
    }
    #[cfg(target_os = "macos")]
    {
        Command::new("open")
            .arg(trimmed)
            .spawn()
            .map_err(|e| format!("Failed to open browser: {e}"))?;
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        Command::new("xdg-open")
            .arg(trimmed)
            .spawn()
            .map_err(|e| format!("Failed to open browser: {e}"))?;
    }
    Ok(())
}

fn find_runtime_root(app: &tauri::AppHandle) -> Option<PathBuf> {
    if let Ok(res_dir) = app.path().resource_dir() {
        for cand in [
            res_dir.join("python-runtime"),
            res_dir.join("resources").join("python-runtime"),
        ] {
            if cand.exists() {
                return Some(cand);
            }
        }
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for ancestor in manifest_dir.ancestors() {
        let dev_rt = ancestor.join("resources").join("python-runtime");
        if dev_rt.exists() {
            return Some(dev_rt);
        }
    }
    None
}

fn find_python_exe(runtime_root: Option<&Path>) -> Option<PathBuf> {
    if let Some(rt) = runtime_root {
        let candidates = if cfg!(windows) {
            vec![
                rt.join("python").join("python.exe"),
                rt.join("venv").join("Scripts").join("python.exe"),
            ]
        } else {
            vec![
                rt.join("python").join("bin").join("python3"),
                rt.join("venv").join("bin").join("python3"),
            ]
        };
        for p in candidates {
            if p.is_file() {
                return Some(p);
            }
        }
    }
    // Workspace dev .venv fallback
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for ancestor in manifest_dir.ancestors() {
        let venv_py = if cfg!(windows) {
            ancestor.join(".venv").join("Scripts").join("python.exe")
        } else {
            ancestor.join(".venv").join("bin").join("python3")
        };
        if venv_py.is_file() {
            return Some(venv_py);
        }
    }
    None
}

fn find_uv_exe(runtime_root: Option<&Path>) -> Option<PathBuf> {
    let uv_name = if cfg!(windows) { "uv.exe" } else { "uv" };
    if let Some(rt) = runtime_root {
        let cand = rt.join("uv").join(uv_name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

fn find_static_dir(runtime_root: Option<&Path>) -> Option<PathBuf> {
    if let Some(rt) = runtime_root {
        let dist = rt.join("frontend-dist");
        if dist.join("index.html").is_file() {
            return Some(dist);
        }
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if let Some(translator_dir) = manifest_dir.parent().and_then(|p| p.parent()) {
        let dist = translator_dir.join("frontend").join("dist");
        if dist.join("index.html").is_file() {
            return Some(dist);
        }
    }
    None
}

fn collect_slang_args<I, S>(args: I) -> Vec<String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    args.into_iter()
        .skip(1)
        .map(|s| s.as_ref().to_string())
        .filter(|s| s.to_ascii_lowercase().ends_with(".slang") && Path::new(s).is_file())
        .collect()
}

fn send_startup_error(app: &tauri::AppHandle, message: &str) {
    if let Some(win) = app.get_webview_window("main") {
        let js = format!(
            "window.__SL_STARTUP_ERROR__ && window.__SL_STARTUP_ERROR__({});",
            serde_json::to_string(message).unwrap_or_else(|_| "\"Unknown startup error\"".into())
        );
        let _ = win.eval(&js);
    }
}

pub fn run() {
    let initial_slang_files = collect_slang_args(std::env::args());

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_single_instance::init(|app, argv, _cwd| {
            let opened = collect_slang_args(argv);
            if let Some(win) = app.get_webview_window("main") {
                let _ = win.unminimize();
                let _ = win.set_focus();
            }
            for path in opened {
                let _ = app.emit("open-slang-file", path);
            }
        }))
        .manage(SidecarState {
            child: Mutex::new(None),
            #[cfg(windows)]
            job: Mutex::new(None),
        })
        .invoke_handler(tauri::generate_handler![open_external_url])
        .setup(move |app| {
            let app_handle = app.handle().clone();
            let open_packs = initial_slang_files.clone();
            let token = Uuid::new_v4().simple().to_string();

            let runtime_root = find_runtime_root(&app_handle);
            let Some(python_exe) = find_python_exe(runtime_root.as_deref()) else {
                send_startup_error(
                    &app_handle,
                    "Could not locate bundled Python runtime (resources/python-runtime).",
                );
                return Ok(());
            };

            let mut cmd = Command::new(&python_exe);
            cmd.args([
                "-m",
                "strangelang_translator.cli",
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--local-desktop",
                "--print-ready-json",
                "--token",
                &token,
            ]);

            if let Some(static_dir) = find_static_dir(runtime_root.as_deref()) {
                cmd.arg("--static-dir").arg(static_dir);
            }
            for pack_path in &open_packs {
                cmd.arg("--open-pack").arg(pack_path);
            }
            if let Some(rt) = runtime_root.as_deref() {
                let sp = if cfg!(windows) {
                    rt.join("site-packages")
                } else {
                    rt.join("site-packages")
                };
                if sp.is_dir() {
                    cmd.env("PYTHONPATH", &sp);
                }
                let dict_cache = rt.join("dict-cache");
                if dict_cache.is_dir() {
                    cmd.env("STRANGELANG_BUNDLED_DICT_DIR", dict_cache);
                }
            }
            if let Some(uv_exe) = find_uv_exe(runtime_root.as_deref()) {
                cmd.env("STRANGELANG_UV_BIN", uv_exe);
            }
            cmd.env("PYTHONUNBUFFERED", "1");
            cmd.stdout(Stdio::piped());
            cmd.stderr(Stdio::null());
            #[cfg(windows)]
            cmd.creation_flags(CREATE_NO_WINDOW);

            match cmd.spawn() {
                Ok(mut child) => {
                    send_startup_progress(&app_handle, 20, "Launching local Python runtime…");
                    let stdout = child.stdout.take();
                    #[cfg(windows)]
                    let job_handle = attach_kill_on_close_job(&child);

                    let state = app_handle.state::<SidecarState>();
                    if let Ok(mut guard) = state.child.lock() {
                        *guard = Some(child);
                    }
                    #[cfg(windows)]
                    if let Ok(mut jguard) = state.job.lock() {
                        *jguard = job_handle;
                    }

                    std::thread::spawn(move || {
                        let Some(out) = stdout else {
                            send_startup_error(&app_handle, "Sidecar stdout pipe unavailable.");
                            return;
                        };
                        let reader = BufReader::new(out);
                        let mut navigated = false;
                        for line in reader.lines().map_while(Result::ok) {
                            let trimmed = line.trim();
                            if !navigated && trimmed.starts_with('{') {
                                if let Ok(prog) =
                                    serde_json::from_str::<StartupProgressEvent>(trimmed)
                                {
                                    if prog.event == "startup_progress" {
                                        send_startup_progress(
                                            &app_handle,
                                            prog.percent,
                                            &prog.message,
                                        );
                                        continue;
                                    }
                                }
                                if let Ok(ready) = serde_json::from_str::<ReadyHandshake>(trimmed) {
                                    navigated = true;
                                    send_startup_progress(&app_handle, 100, "Opening workspace…");
                                    let target_url = format!(
                                        "http://127.0.0.1:{}/?token={}",
                                        ready.port, token
                                    );
                                    if let Some(win) = app_handle.get_webview_window("main") {
                                        let js = format!(
                                            "window.location.replace({});",
                                            serde_json::to_string(&target_url)
                                                .unwrap_or_else(|_| "\"about:blank\"".into())
                                        );
                                        let _ = win.eval(&js);
                                    }
                                }
                            }
                        }
                        if !navigated {
                            send_startup_error(
                                &app_handle,
                                "Local StrangeLang Translator backend exited before becoming ready.",
                            );
                        }
                    });
                }
                Err(exc) => {
                    send_startup_error(
                        &app_handle,
                        &format!("Failed to launch Translator backend: {exc}"),
                    );
                }
            }
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building StrangeLang Translator desktop application")
        .run(|app_handle, event| {
            if matches!(
                event,
                tauri::RunEvent::ExitRequested { .. } | tauri::RunEvent::Exit
            ) {
                app_handle.state::<SidecarState>().shutdown();
            }
        });
}
