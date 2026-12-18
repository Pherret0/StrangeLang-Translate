import React, { useRef, useState } from "react";
import type { PackSummary, TranslatorCapabilities } from "../types/translator";

interface PackBarProps {
  packs: PackSummary[];
  activePack: PackSummary | null;
  capabilities: TranslatorCapabilities;
  isUploading: boolean;
  onSelectPack: (packId: string) => void;
  onUploadFile: (file: File) => void;
  onOpenLocalFile?: () => void;
  onDeletePack: (packId: string) => void;
  onOpenLicence: () => void;
}

export const PackBar: React.FC<PackBarProps> = ({
  packs,
  activePack,
  capabilities,
  isUploading,
  onSelectPack,
  onUploadFile,
  onOpenLocalFile,
  onDeletePack,
  onOpenLicence
}) => {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);

  const handleFiles = (files: FileList | null) => {
    if (!files || files.length === 0) return;
    onUploadFile(files[0]);
  };

  if (packs.length === 0) {
    return (
      <div
        className={`sl-dropzone ${dragging ? "dragging" : ""}`}
        onDragOver={(e) => {
          if (!capabilities.allow_pack_upload) return;
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          if (capabilities.allow_pack_upload) {
            handleFiles(e.dataTransfer.files);
          }
        }}
      >
        <h2 style={{ marginTop: 0, fontSize: "1.15rem" }}>No Language Packs Loaded</h2>
        {capabilities.allow_pack_upload ? (
          <>
            <p style={{ color: "var(--text-muted)", maxWidth: "540px", margin: "0.5rem auto 1.2rem" }}>
              Drop a compiled <code>.slang</code> language pack here or choose one from your computer. Uploaded packs remain private to your browser session and are cleared from server memory after inactivity.
            </p>
            <input
              ref={inputRef}
              type="file"
              accept=".slang"
              style={{ display: "none" }}
              onChange={(e) => {
                handleFiles(e.target.files);
                e.target.value = "";
              }}
            />
            <div className="sl-row" style={{ justifyContent: "center", gap: "0.5rem" }}>
              {capabilities.local_desktop_mode && onOpenLocalFile && (
                <button
                  type="button"
                  className="sl-btn sl-btn-primary"
                  disabled={isUploading}
                  onClick={onOpenLocalFile}
                >
                  Open .slang File…
                </button>
              )}
              <button
                type="button"
                className={`sl-btn ${capabilities.local_desktop_mode ? "" : "sl-btn-primary"}`}
                disabled={isUploading}
                onClick={() => inputRef.current?.click()}
              >
                {isUploading ? "Loading pack..." : "Load .slang Pack"}
              </button>
            </div>
          </>
        ) : (
          <p style={{ color: "var(--text-muted)" }}>
            This server currently has no public language packs mounted and visitor uploads are disabled.
          </p>
        )}
      </div>
    );
  }

  const isShareAlike = activePack?.dataset_licence_policy === "allow_sharealike";

  return (
    <div className="sl-packbar">
      <div className="sl-packbar-left">
        <label htmlFor="sl-pack-select" style={{ fontSize: "0.85rem", fontWeight: 600 }}>
          Language Pack:
        </label>
        <select
          id="sl-pack-select"
          className="sl-select"
          value={activePack?.pack_id ?? ""}
          onChange={(e) => onSelectPack(e.target.value)}
        >
          {packs.map((p) => (
            <option key={p.pack_id} value={p.pack_id}>
              {p.family_name} (
              {p.source === "server"
                ? "Server"
                : p.source === "local"
                  ? `Local — ${p.filename}`
                  : `Browser Session — ${p.filename}`}
              )
            </option>
          ))}
        </select>

        {(activePack?.source === "ephemeral" || activePack?.source === "local") && (
          <button
            type="button"
            className="sl-btn"
            title={
              activePack.source === "local"
                ? "Close this local .slang pack"
                : "Remove uploaded pack from browser and server RAM"
            }
            onClick={() => onDeletePack(activePack.pack_id)}
          >
            {activePack.source === "local" ? "Close Pack" : "Remove Upload"}
          </button>
        )}

        {capabilities.local_desktop_mode && onOpenLocalFile && (
          <button
            type="button"
            className="sl-btn sl-btn-primary"
            disabled={isUploading}
            onClick={onOpenLocalFile}
          >
            Open .slang File…
          </button>
        )}

        {capabilities.allow_pack_upload && (
          <>
            <input
              ref={inputRef}
              type="file"
              accept=".slang"
              style={{ display: "none" }}
              onChange={(e) => {
                handleFiles(e.target.files);
                e.target.value = "";
              }}
            />
            <button
              type="button"
              className="sl-btn"
              disabled={isUploading}
              onClick={() => inputRef.current?.click()}
            >
              {isUploading ? "Uploading..." : "+ Upload .slang"}
            </button>
          </>
        )}
      </div>

      {activePack && (
        <div className="sl-packbar-right">
          <button
            type="button"
            className={`sl-licence-pill ${isShareAlike ? "sharealike" : "permissive"}`}
            onClick={onOpenLicence}
            title="Inspect dataset licence and attributions for this pack"
          >
            {isShareAlike ? "Licence: CC BY-SA 4.0 ShareAlike" : "Licence: Permissive Only"}
          </button>
        </div>
      )}
    </div>
  );
};
