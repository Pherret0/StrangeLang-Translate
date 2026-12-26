import {
  deleteLocalPackBlob,
  getLocalPackBlob,
  saveLocalPackBlob
} from "../storage/ephemeralPacks";
import type {
  KaikkiBuildJob,
  OfflineDictionaryStatus,
  PackSummary,
  ParserInstallJob,
  ParserOptionsResponse,
  TranslateRequest,
  TranslateResponse,
  TranslateCapabilities,
  UpdateCheckResponse
} from "../types/translate";

export class ApiError extends Error {
  status: number;
  code: string;

  constructor(status: number, code: string, message: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

async function parseError(res: Response): Promise<ApiError> {
  try {
    const body = await res.json();
    const detail = body?.detail;
    if (detail && typeof detail === "object") {
      return new ApiError(
        res.status,
        String(detail.code ?? "error"),
        String(detail.message ?? res.statusText)
      );
    }
    return new ApiError(res.status, "error", String(detail ?? res.statusText));
  } catch {
    return new ApiError(res.status, "error", res.statusText || `HTTP ${res.status}`);
  }
}

export class TranslateApiClient {
  private baseUrl: string;
  private onPackReattached?: (oldPackId: string, newPack: PackSummary) => void;

  constructor(
    baseUrl = "",
    onPackReattached?: (oldPackId: string, newPack: PackSummary) => void
  ) {
    this.baseUrl = baseUrl.replace(/\/+$/, "");
    this.onPackReattached = onPackReattached;
  }

  setPackReattachedHandler(
    handler: (oldPackId: string, newPack: PackSummary) => void
  ): void {
    this.onPackReattached = handler;
  }

  async getConfig(): Promise<TranslateCapabilities> {
    const res = await fetch(`${this.baseUrl}/api/config`, { credentials: "same-origin" });
    if (!res.ok) throw await parseError(res);
    return (await res.json()) as TranslateCapabilities;
  }

  async listPacks(): Promise<PackSummary[]> {
    const res = await fetch(`${this.baseUrl}/api/packs`, { credentials: "same-origin" });
    if (!res.ok) throw await parseError(res);
    const data = (await res.json()) as { packs: PackSummary[] };
    return data.packs ?? [];
  }

  async uploadPack(file: File | Blob, filename?: string): Promise<PackSummary> {
    const name = filename ?? (file instanceof File ? file.name : "uploaded.slang");
    const buffer = await file.arrayBuffer();
    const pack = await this.uploadBuffer(buffer, name);
    await saveLocalPackBlob({
      packId: pack.pack_id,
      filename: name,
      familyName: pack.family_name,
      data: buffer,
      savedAt: Date.now()
    });
    return pack;
  }

  async uploadBuffer(buffer: ArrayBuffer, filename: string): Promise<PackSummary> {
    const form = new FormData();
    form.append("file", new Blob([buffer], { type: "application/octet-stream" }), filename);
    const res = await fetch(`${this.baseUrl}/api/packs/upload`, {
      method: "POST",
      body: form,
      credentials: "same-origin"
    });
    if (!res.ok) throw await parseError(res);
    return (await res.json()) as PackSummary;
  }

  async deletePack(packId: string): Promise<void> {
    await deleteLocalPackBlob(packId);
    const res = await fetch(`${this.baseUrl}/api/packs/${encodeURIComponent(packId)}`, {
      method: "DELETE",
      credentials: "same-origin"
    });
    if (!res.ok && res.status !== 404) {
      throw await parseError(res);
    }
  }

  private async tryReattachPack(expiredPackId: string): Promise<PackSummary | null> {
    const cached = await getLocalPackBlob(expiredPackId);
    if (!cached) return null;
    const restored = await this.uploadBuffer(cached.data, cached.filename);
    await deleteLocalPackBlob(expiredPackId);
    await saveLocalPackBlob({
      packId: restored.pack_id,
      filename: cached.filename,
      familyName: restored.family_name,
      data: cached.data,
      savedAt: Date.now()
    });
    this.onPackReattached?.(expiredPackId, restored);
    return restored;
  }

  async translate(req: TranslateRequest): Promise<TranslateResponse> {
    const send = async (payload: TranslateRequest): Promise<Response> =>
      fetch(`${this.baseUrl}/api/translate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        credentials: "same-origin"
      });

    let res = await send(req);
    if (res.status === 410) {
      const err = await parseError(res);
      if (err.code === "pack_expired") {
        const restored = await this.tryReattachPack(req.pack_id);
        if (restored) {
          res = await send({ ...req, pack_id: restored.pack_id });
        } else {
          throw err;
        }
      } else {
        throw err;
      }
    }
    if (!res.ok) throw await parseError(res);
    return (await res.json()) as TranslateResponse;
  }

  async translateFile(
    file: File,
    opts: Omit<TranslateRequest, "text">
  ): Promise<TranslateResponse> {
    const send = async (packId: string): Promise<Response> => {
      const form = new FormData();
      form.append("file", file);
      form.append("pack_id", packId);
      form.append("source_lang", opts.source_lang);
      form.append("target_lang", opts.target_lang);
      if (opts.register) form.append("register", opts.register);
      form.append("disambiguation_mode", opts.disambiguation_mode);
      form.append("manual_tags_json", JSON.stringify(opts.manual_tags ?? {}));
      form.append("include_ipa", String(opts.include_ipa));
      return fetch(`${this.baseUrl}/api/translate/file`, {
        method: "POST",
        body: form,
        credentials: "same-origin"
      });
    };

    let res = await send(opts.pack_id);
    if (res.status === 410) {
      const err = await parseError(res);
      if (err.code === "pack_expired") {
        const restored = await this.tryReattachPack(opts.pack_id);
        if (restored) {
          res = await send(restored.pack_id);
        } else {
          throw err;
        }
      } else {
        throw err;
      }
    }
    if (!res.ok) throw await parseError(res);
    return (await res.json()) as TranslateResponse;
  }

  async openLocalPack(path: string): Promise<PackSummary> {
    const res = await fetch(`${this.baseUrl}/api/local/packs/open`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path }),
      credentials: "same-origin"
    });
    if (!res.ok) throw await parseError(res);
    return (await res.json()) as PackSummary;
  }

  async getLocalParserOptions(): Promise<ParserOptionsResponse> {
    const res = await fetch(`${this.baseUrl}/api/local/parser/options`, {
      credentials: "same-origin"
    });
    if (!res.ok) throw await parseError(res);
    return (await res.json()) as ParserOptionsResponse;
  }

  async selectLocalParser(
    modelId: string,
    backend = "auto"
  ): Promise<{ current_model: string; current_backend: string }> {
    const res = await fetch(`${this.baseUrl}/api/local/parser/select`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_id: modelId, backend }),
      credentials: "same-origin"
    });
    if (!res.ok) throw await parseError(res);
    return (await res.json()) as { current_model: string; current_backend: string };
  }

  async installLocalParser(modelId: string, useCuda = false): Promise<ParserInstallJob> {
    const res = await fetch(`${this.baseUrl}/api/local/parser/install`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_id: modelId, use_cuda: useCuda }),
      credentials: "same-origin"
    });
    if (!res.ok) throw await parseError(res);
    return (await res.json()) as ParserInstallJob;
  }

  async getLocalParserInstallStatus(jobId: string): Promise<ParserInstallJob> {
    const res = await fetch(
      `${this.baseUrl}/api/local/parser/install/${encodeURIComponent(jobId)}`,
      { credentials: "same-origin" }
    );
    if (!res.ok) throw await parseError(res);
    return (await res.json()) as ParserInstallJob;
  }

  async getLocalOfflineDictionary(): Promise<OfflineDictionaryStatus> {
    const res = await fetch(`${this.baseUrl}/api/local/offline-dictionary`, {
      credentials: "same-origin"
    });
    if (!res.ok) throw await parseError(res);
    return (await res.json()) as OfflineDictionaryStatus;
  }

  async mountLocalOfflineDictionary(path: string): Promise<OfflineDictionaryStatus> {
    const res = await fetch(`${this.baseUrl}/api/local/offline-dictionary/mount`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path }),
      credentials: "same-origin"
    });
    if (!res.ok) throw await parseError(res);
    return (await res.json()) as OfflineDictionaryStatus;
  }

  async unmountLocalOfflineDictionary(): Promise<OfflineDictionaryStatus> {
    const res = await fetch(`${this.baseUrl}/api/local/offline-dictionary/unmount`, {
      method: "POST",
      credentials: "same-origin"
    });
    if (!res.ok) throw await parseError(res);
    return (await res.json()) as OfflineDictionaryStatus;
  }

  async buildLocalOfflineDictionary(
    inputPath: string,
    outputPath?: string
  ): Promise<KaikkiBuildJob> {
    const res = await fetch(`${this.baseUrl}/api/local/offline-dictionary/build`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ input_path: inputPath, output_path: outputPath || null }),
      credentials: "same-origin"
    });
    if (!res.ok) throw await parseError(res);
    return (await res.json()) as KaikkiBuildJob;
  }

  async getLocalOfflineDictionaryBuildStatus(jobId: string): Promise<KaikkiBuildJob> {
    const res = await fetch(
      `${this.baseUrl}/api/local/offline-dictionary/build/${encodeURIComponent(jobId)}`,
      { credentials: "same-origin" }
    );
    if (!res.ok) throw await parseError(res);
    return (await res.json()) as KaikkiBuildJob;
  }

  async checkForUpdates(): Promise<UpdateCheckResponse> {
    const res = await fetch(`${this.baseUrl}/api/update-check`, { credentials: "same-origin" });
    if (!res.ok) throw await parseError(res);
    return (await res.json()) as UpdateCheckResponse;
  }

  async updatePreferences(prefs: {
    check_for_updates?: boolean;
    dismissed_update_version?: string | null;
    ipa_ui_font?: "andika" | "gentium" | "system";
    ipa_readout_font?: "gentium" | "andika" | "system";
    show_advanced_typology?: boolean;
    enable_extipa?: boolean;
    enable_para_ipa?: boolean;
    show_rare_typology?: boolean;
  }): Promise<{
    check_for_updates: boolean;
    dismissed_update_version?: string | null;
    ipa_ui_font?: "andika" | "gentium" | "system";
    ipa_readout_font?: "gentium" | "andika" | "system";
    show_advanced_typology?: boolean;
    enable_extipa?: boolean;
    enable_para_ipa?: boolean;
    show_rare_typology?: boolean;
  }> {
    const res = await fetch(`${this.baseUrl}/api/local/update-preferences`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(prefs),
      credentials: "same-origin"
    });
    if (!res.ok) throw await parseError(res);
    return (await res.json()) as {
      check_for_updates: boolean;
      dismissed_update_version?: string | null;
      ipa_ui_font?: "andika" | "gentium" | "system";
      ipa_readout_font?: "gentium" | "andika" | "system";
      show_advanced_typology?: boolean;
      enable_extipa?: boolean;
      enable_para_ipa?: boolean;
      show_rare_typology?: boolean;
    };
  }
}
