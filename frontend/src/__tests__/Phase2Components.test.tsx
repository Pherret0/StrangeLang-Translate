import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { AmbiguityDrawer } from "../components/AmbiguityDrawer";
import { IpaFontModal } from "../components/IpaFontModal";
import type { AmbiguityPrompt } from "../types/translate";

describe("Phase 2 Translate Frontend Components", () => {
  it("renders IpaFontModal with independent UI and readout font selectors and previews", () => {
    const onChange = vi.fn();
    const onClose = vi.fn();
    render(
      <IpaFontModal
        open={true}
        onClose={onClose}
        uiFont="andika"
        readoutFont="gentium"
        onChangeFonts={onChange}
      />
    );
    expect(screen.getByTestId("ipa-ui-font-preview")).toBeTruthy();
    expect(screen.getByTestId("ipa-readout-font-preview")).toBeTruthy();

    const uiRadios = screen.getAllByRole("radio", { name: /Gentium/i });
    fireEvent.click(uiRadios[0]);
    fireEvent.click(screen.getByRole("button", { name: "Save Fonts" }));

    expect(onChange).toHaveBeenCalledWith({ uiFont: "gentium", readoutFont: "gentium" });
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("groups blocking vs silent_default prompts and applies batch overrides", () => {
    const prompts: AmbiguityPrompt[] = [
      {
        prompt_id: "p1",
        kind: "information_asymmetry",
        token_index: 0,
        source_span: "saw",
        context_sentence: "She saw him and ran.",
        question: "Past vs Remote Past for 'saw'?",
        recommended_option_id: "Tense=Past",
        severity: "silent_default",
        category: "tense_remoteness",
        options: [
          { option_id: "Tense=Past", label: "Recent Past", detail: "Default", confidence: 0.85, feature_patch: { Tense: "Past" }, mark_proper_noun: false },
          { option_id: "Tense=RemPast", label: "Remote Past", detail: "Distant", confidence: 0.15, feature_patch: { Tense: "RemPast" }, mark_proper_noun: false }
        ]
      },
      {
        prompt_id: "p2",
        kind: "information_asymmetry",
        token_index: 3,
        source_span: "ran",
        context_sentence: "She saw him and ran.",
        question: "Past vs Remote Past for 'ran'?",
        recommended_option_id: "Tense=Past",
        severity: "silent_default",
        category: "tense_remoteness",
        options: [
          { option_id: "Tense=Past", label: "Recent Past", detail: "Default", confidence: 0.85, feature_patch: { Tense: "Past" }, mark_proper_noun: false },
          { option_id: "Tense=RemPast", label: "Remote Past", detail: "Distant", confidence: 0.15, feature_patch: { Tense: "RemPast" }, mark_proper_noun: false }
        ]
      }
    ];
    const onApply = vi.fn();
    render(
      <AmbiguityDrawer
        prompts={prompts}
        existingTags={{}}
        isOpen={true}
        onClose={vi.fn()}
        onApply={onApply}
      />
    );
    expect(screen.getByText(/Smart Defaults \(Optional\) \(2\)/i)).toBeTruthy();
    expect(screen.getByTestId("batch-override-bar")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /Set all: Remote Past/i }));
    fireEvent.click(screen.getByRole("button", { name: /Apply & Translate/i }));
    expect(onApply).toHaveBeenCalledWith({ p1: "Tense=RemPast", p2: "Tense=RemPast" });
  });
});
