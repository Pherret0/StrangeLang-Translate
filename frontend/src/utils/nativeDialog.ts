export interface FileFilter {
  name: string;
  extensions: string[];
}

export function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export async function pickOpenFile(options?: {
  title?: string;
  filters?: FileFilter[];
  defaultPath?: string;
}): Promise<string | null> {
  if (!isTauriRuntime()) return null;
  try {
    const { open } = await import("@tauri-apps/plugin-dialog");
    const picked = await open({
      title: options?.title,
      multiple: false,
      directory: false,
      defaultPath: options?.defaultPath,
      filters: options?.filters
    });
    if (typeof picked === "string" && picked.trim()) {
      return picked;
    }
    return null;
  } catch {
    return null;
  }
}

export async function pickDirectory(options?: {
  title?: string;
  defaultPath?: string;
}): Promise<string | null> {
  if (!isTauriRuntime()) return null;
  try {
    const { open } = await import("@tauri-apps/plugin-dialog");
    const picked = await open({
      title: options?.title,
      multiple: false,
      directory: true,
      defaultPath: options?.defaultPath
    });
    if (typeof picked === "string" && picked.trim()) {
      return picked;
    }
    return null;
  } catch {
    return null;
  }
}

export async function pickSaveFile(options?: {
  title?: string;
  filters?: FileFilter[];
  defaultPath?: string;
}): Promise<string | null> {
  if (!isTauriRuntime()) return null;
  try {
    const { save } = await import("@tauri-apps/plugin-dialog");
    const picked = await save({
      title: options?.title,
      defaultPath: options?.defaultPath,
      filters: options?.filters
    });
    if (typeof picked === "string" && picked.trim()) {
      return picked;
    }
    return null;
  } catch {
    return null;
  }
}

export function openExternalUrl(url: string): void {
  if (!url) return;
  if (isTauriRuntime()) {
    void (async () => {
      try {
        const { invoke } = await import("@tauri-apps/api/core");
        await invoke("open_external_url", { url });
      } catch {
        window.open(url, "_blank", "noopener,noreferrer");
      }
    })();
    return;
  }
  window.open(url, "_blank", "noopener,noreferrer");
}
