import React from "react";
import type { PackSummary } from "../types/translator";

interface LicenceModalProps {
  pack: PackSummary | null;
  isOpen: boolean;
  onClose: () => void;
}

export const LicenceModal: React.FC<LicenceModalProps> = ({ pack, isOpen, onClose }) => {
  if (!isOpen || !pack) return null;

  const isShareAlike = pack.dataset_licence_policy === "allow_sharealike";

  return (
    <div className="sl-modal-backdrop" role="dialog" aria-modal="true" aria-label="Pack Licence and Attribution">
      <div className="sl-modal">
        <div className="sl-modal-header">
          <strong>Pack Licence &amp; Dataset Attribution — {pack.family_name}</strong>
          <button type="button" className="sl-btn" onClick={onClose}>
            Close
          </button>
        </div>
        <div className="sl-modal-body">
          <p style={{ margin: 0 }}>
            <strong>Runtime Policy:</strong>{" "}
            <span className={`sl-licence-pill ${isShareAlike ? "sharealike" : "permissive"}`}>
              {isShareAlike ? "ShareAlike Enabled (CC BY-SA 4.0)" : "Permissive Datasets Only"}
            </span>
          </p>
          <p style={{ margin: 0, color: "var(--text-muted)", fontSize: "0.9rem" }}>
            {pack.licence_notice}
          </p>
          {pack.datasets_used.length > 0 ? (
            <div>
              <strong style={{ display: "block", marginBottom: "0.4rem" }}>Recorded Source Datasets</strong>
              <ul style={{ margin: 0, paddingLeft: "1.2rem", fontSize: "0.88rem" }}>
                {pack.datasets_used.map((ds, i) => (
                  <li key={ds.dataset_id ?? String(i)}>
                    <strong>{ds.name ?? ds.dataset_id}</strong> — {ds.licence ?? "Unknown licence"}
                    {ds.url ? ` (${ds.url})` : ""}
                  </li>
                ))}
              </ul>
            </div>
          ) : (
            <p style={{ margin: 0, fontSize: "0.88rem", color: "var(--text-faint)" }}>
              No external datasets were recorded inside this pack&apos;s manifest.
            </p>
          )}
          <hr style={{ border: "none", borderTop: "1px solid var(--border)", width: "100%" }} />
          <p style={{ margin: 0, fontSize: "0.82rem", color: "var(--text-faint)" }}>
            The StrangeLang Web Translator runtime is open-source software licensed under the BSD 3-Clause Licence.
          </p>
        </div>
      </div>
    </div>
  );
};
