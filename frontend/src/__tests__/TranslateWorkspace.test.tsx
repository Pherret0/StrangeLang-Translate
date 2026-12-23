import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import { TranslateApiClient } from "../api/client";
import { TranslateWorkspace } from "../components/TranslateWorkspace";
import * as ephemeralStore from "../storage/ephemeralPacks";
import type { PackSummary, TranslateCapabilities } from "../types/translate";

const SAMPLE_CAPS: TranslateCapabilities = {
  allow_pack_upload: true,
  max_text_chars: 50000,
  max_file_upload_mb: 2,
  max_pack_upload_mb: 25,
  pack_idle_ttl_seconds: 1800,
  kaikki_offline_mounted: false,
  live_kaikki_enabled: true
};

const SAMPLE_PACK: PackSummary = {
  pack_id: "srv:kesh",
  source: "server",
  filename: "kesh.slang",
  family_name: "KeshFamily",
  root_node_id: "proto",
  languages: [
    { node_id: "proto", name: "Proto-Kesh", registers: ["neutral", "formal"] },
    { node_id: "coastal", name: "Coastal Kesh", registers: ["neutral", "formal"] }
  ],
  dataset_licence_policy: "permissive_only",
  licence_notice: "Permissive-only dataset policy (MIT / BSD / CC BY attribution only).",
  datasets_used: [{ dataset_id: "britfone", name: "Britfone", licence: "MIT" }]
};

describe("TranslateWorkspace & Web App", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    window.localStorage.clear();
  });

  it("translates instantly, toggles optional IPA (with zero gloss), reviews ambiguities & displays rate notice", async () => {
    const user = userEvent.setup();
    const client = new TranslateApiClient("");
    const spy = vi.spyOn(client, "translate").mockImplementation(async (req) => ({
      status: req.disambiguation_mode === "interactive" && Object.keys(req.manual_tags).length === 0
        ? "needs_disambiguation"
        : "complete",
      text: req.manual_tags["0:asymmetry:Def"] === "propn" ? "Danglars" : "Kano tana.",
      ipa: req.include_ipa ? "/kano tana/" : null,
      unresolved_prompts: Object.keys(req.manual_tags).length
        ? []
        : [
            {
              prompt_id: "0:asymmetry:Def",
              kind: "information_asymmetry",
              token_index: 0,
              source_span: "Danglars",
              context_sentence: "Danglars runs.",
              question: "Mark definiteness or Proper Noun?",
              recommended_option_id: "def",
              options: [
                {
                  option_id: "def",
                  label: "Definite",
                  detail: "Use definite marking",
                  confidence: 0.6,
                  feature_patch: { Definiteness: "Def" },
                  mark_proper_noun: false
                },
                {
                  option_id: "propn",
                  label: "Mark as Proper Noun (keep untranslated)",
                  detail: "Treat Danglars as an untranslated name",
                  confidence: 0.4,
                  feature_patch: {} as Record<string, string>,
                  mark_proper_noun: true
                }
              ]
            }
          ],
      applied_tags: req.manual_tags,
      oov_borrowings: ["galimatias|NOUN -> /galimatias/"],
      warnings: [],
      rate_limit_notice: "Live Wiktionary lookup reached a temporary rate cap (session) for 1 word.",
      rate_limited_words: ["galimatias"],
      sentence_count: 1,
      paragraph_count: 1
    }));

    render(
      <TranslateWorkspace
        activePack={SAMPLE_PACK}
        capabilities={SAMPLE_CAPS}
        apiClient={client}
      />
    );

    await user.type(screen.getByLabelText("Source text"), "Danglars runs.");
    await user.click(screen.getByRole("button", { name: "Translate" }));

    expect(await screen.findByTestId("translation-output")).toHaveTextContent("Kano tana.");
    expect(screen.queryByTestId("ipa-output")).not.toBeInTheDocument();
    expect(screen.queryByText(/gloss/i)).not.toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent("temporary rate cap");

    // Toggle Show IPA -> fetches and shows IPA
    await user.click(screen.getByLabelText("Show IPA"));
    expect(await screen.findByTestId("ipa-output")).toHaveTextContent("/kano tana/");
    expect(screen.getByLabelText("Include IPA in .txt download")).toBeInTheDocument();
    expect(spy).toHaveBeenLastCalledWith(expect.objectContaining({ include_ipa: true }));

    // Open Review Ambiguities drawer and re-tag Danglars as Proper Noun
    await user.click(screen.getByRole("button", { name: "Review Ambiguities (1)" }));
    expect(screen.getByText(/Treat Danglars as an untranslated name/)).toBeInTheDocument();
    await user.click(screen.getByRole("radio", { name: /Mark as Proper Noun/ }));
    await user.click(screen.getByRole("button", { name: /Apply/ }));

    expect(await screen.findByTestId("translation-output")).toHaveTextContent("Danglars");
  });

  it("transparently re-uploads expired ephemeral pack from IndexedDB on 410 pack_expired", async () => {
    const buf = new Uint8Array([1, 2, 3, 4]).buffer;
    vi.spyOn(ephemeralStore, "getLocalPackBlob").mockResolvedValue({
      packId: "up:old",
      filename: "custom.slang",
      familyName: "CustomLang",
      data: buf,
      savedAt: Date.now()
    });
    vi.spyOn(ephemeralStore, "deleteLocalPackBlob").mockResolvedValue();
    vi.spyOn(ephemeralStore, "saveLocalPackBlob").mockResolvedValue();

    const restoredPack: PackSummary = {
      ...SAMPLE_PACK,
      pack_id: "up:restored",
      source: "ephemeral",
      filename: "custom.slang"
    };
    const reattachSpy = vi.fn();
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ detail: { code: "pack_expired", message: "Expired" } }), {
          status: 410,
          headers: { "Content-Type": "application/json" }
        })
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify(restoredPack), {
          status: 200,
          headers: { "Content-Type": "application/json" }
        })
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            status: "complete",
            text: "Restored output",
            ipa: null,
            unresolved_prompts: [],
            applied_tags: {},
            oov_borrowings: [],
            warnings: [],
            rate_limit_notice: null,
            rate_limited_words: [],
            sentence_count: 1,
            paragraph_count: 1
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        )
      );
    vi.stubGlobal("fetch", fetchMock);

    const client = new TranslateApiClient("", reattachSpy);
    const out = await client.translate({
      pack_id: "up:old",
      source_lang: "english",
      target_lang: "coastal",
      text: "Hello.",
      disambiguation_mode: "auto_review",
      manual_tags: {},
      include_ipa: false
    });

    expect(out.text).toBe("Restored output");
    expect(reattachSpy).toHaveBeenCalledWith("up:old", restoredPack);
    expect(fetchMock).toHaveBeenCalledTimes(3);
  });

  it("toggles Light/Dark theme and opens Licence & Attribution modal", async () => {
    const user = userEvent.setup();
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith("/api/config")) {
          return new Response(JSON.stringify(SAMPLE_CAPS), {
            status: 200,
            headers: { "Content-Type": "application/json" }
          });
        }
        return new Response(JSON.stringify({ packs: [SAMPLE_PACK] }), {
          status: 200,
          headers: { "Content-Type": "application/json" }
        });
      })
    );

    render(<App />);
    expect(await screen.findByText("KeshFamily (Server)")).toBeInTheDocument();

    const themeBtn = screen.getByRole("button", { name: "Toggle theme" });
    fireEvent.click(themeBtn);
    expect(document.documentElement.getAttribute("data-theme")).toBe("dark");

    await user.click(screen.getByRole("button", { name: /Licence: Permissive Only/i }));
    expect(await screen.findByText(/Britfone/)).toBeInTheDocument();
  });

  it("displays a passive plain-English parser badge in the header without a switch button", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith("/api/config")) {
          return new Response(
            JSON.stringify({
              ...SAMPLE_CAPS,
              parser_model: "en_core_web_md",
              parser_backend: "cpu"
            }),
            { status: 200, headers: { "Content-Type": "application/json" } }
          );
        }
        return new Response(JSON.stringify({ packs: [SAMPLE_PACK] }), {
          status: 200,
          headers: { "Content-Type": "application/json" }
        });
      })
    );

    render(<App />);
    const badge = await screen.findByText("Parser: Fast & Balanced (CPU)");
    expect(badge.tagName).toBe("SPAN");
    expect(badge).toHaveAttribute(
      "title",
      "Active English parser: Fast & Balanced (en_core_web_md, CPU)"
    );
    expect(screen.queryByRole("button", { name: /Parser:/i })).not.toBeInTheDocument();
    expect(screen.queryByRole("dialog", { name: /Parser/i })).not.toBeInTheDocument();
  });

  it("enables Parser modal with CUDA option, Offline Dictionary modal, and update banner in local_desktop_mode", async () => {
    const user = userEvent.setup();
    const installCalls: Array<{ model_id: string; use_cuda: boolean }> = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.endsWith("/api/config")) {
          return new Response(
            JSON.stringify({
              ...SAMPLE_CAPS,
              local_desktop_mode: true,
              nvidia_gpu_detected: true,
              parser_model: "en_core_web_md",
              parser_backend: "cpu"
            }),
            { status: 200, headers: { "Content-Type": "application/json" } }
          );
        }
        if (url.endsWith("/api/packs")) {
          return new Response(JSON.stringify({ packs: [SAMPLE_PACK] }), {
            status: 200,
            headers: { "Content-Type": "application/json" }
          });
        }
        if (url.endsWith("/api/update-check")) {
          return new Response(
            JSON.stringify({
              checked: true,
              update_available: true,
              current_version: "0.1.0",
              latest_version: "0.2.0",
              release_url: "https://github.com/Pherret0/StrangeLang-Translate/releases/tag/v0.2.0"
            }),
            { status: 200, headers: { "Content-Type": "application/json" } }
          );
        }
        if (url.endsWith("/api/local/parser/options")) {
          return new Response(
            JSON.stringify({
              current_model: "en_core_web_md",
              current_backend: "cpu",
              nvidia_gpu: { detected: true, name: "RTX 4070" },
              overlay_dir: "C:/Users/test/AppData/Local/StrangeLang/parser_overlay/py313",
              models: [
                {
                  id: "en_core_web_trf",
                  label: "Best Accuracy (en_core_web_trf)",
                  installed: false,
                  download_size_hint: "~700 MB",
                  summary: "Best overall grammar accuracy.",
                  caveat: "Higher memory usage.",
                  is_warning: false
                },
                {
                  id: "en_core_web_md",
                  label: "Fast & Balanced (en_core_web_md)",
                  installed: true,
                  download_size_hint: "~55 MB",
                  summary: "Fast default model.",
                  caveat: "Less accurate on complex dialogue.",
                  is_warning: false
                }
              ]
            }),
            { status: 200, headers: { "Content-Type": "application/json" } }
          );
        }
        if (url.endsWith("/api/local/parser/install")) {
          const parsed = JSON.parse(String(init?.body ?? "{}"));
          installCalls.push(parsed);
          return new Response(
            JSON.stringify({
              job_id: "job_1",
              model_id: parsed.model_id,
              use_cuda: parsed.use_cuda,
              status: "completed",
              progress: 1.0,
              stage: "Installed",
              message: "Ready"
            }),
            { status: 200, headers: { "Content-Type": "application/json" } }
          );
        }
        if (url.endsWith("/api/local/offline-dictionary")) {
          return new Response(
            JSON.stringify({ mounted: false, path: null, entry_count: null, size_bytes: null }),
            { status: 200, headers: { "Content-Type": "application/json" } }
          );
        }
        return new Response(JSON.stringify({}), {
          status: 200,
          headers: { "Content-Type": "application/json" }
        });
      })
    );

    render(<App />);
    expect(await screen.findByText(/New version/i)).toBeInTheDocument();
    expect(screen.queryByText("Read-Only .slang Runtime")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Open .slang File…" })).toBeInTheDocument();

    const parserBtn = await screen.findByRole("button", { name: /Parser: Fast & Balanced/i });
    await user.click(parserBtn);
    const parserDialog = await screen.findByRole("dialog", { name: "English Grammar Parser" });
    expect(parserDialog).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Cancel" })).not.toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: "Close" })).toHaveLength(1);
    expect(screen.getByRole("button", { name: "Use Selected Parser" })).toBeInTheDocument();

    // Install Model button renders left of the download size pill
    const installBtn = screen.getByRole("button", { name: "Install Model" });
    const sizePill = screen.getByText("~700 MB");
    expect(
      Boolean(installBtn.compareDocumentPosition(sizePill) & Node.DOCUMENT_POSITION_FOLLOWING)
    ).toBe(true);

    const cudaCheckbox = screen.getByRole("checkbox", { name: /Use NVIDIA CUDA acceleration/i });
    await user.click(cudaCheckbox);
    await user.click(installBtn);
    await waitFor(() => expect(installCalls).toHaveLength(1));
    expect(installCalls[0]).toEqual({ model_id: "en_core_web_trf", use_cuda: true });

    await user.click(screen.getByRole("button", { name: "Close" }));
    await user.click(screen.getByRole("button", { name: "Offline Dictionary" }));
    expect(
      await screen.findByRole("dialog", { name: "Offline Pronunciation Dictionary" })
    ).toBeInTheDocument();
    expect(screen.getByText(/raw-wiktextract-data\.jsonl\.gz/i)).toBeInTheDocument();
    expect(
      screen.getByRole("link", { name: /https:\/\/kaikki\.org\/dictionary\/rawdata\.html/i })
    ).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Copy URL" })).toBeInTheDocument();
  });
});
