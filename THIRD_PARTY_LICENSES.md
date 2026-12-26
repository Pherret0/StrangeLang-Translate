# Third-Party Licences & Dataset Attributions

`strangelang-translate` integrates permissive open-source software libraries and optional linguistic datasets. Each `.slang` pack loaded at runtime strictly governs which datasets may be consulted (`permissive_only` vs `allow_sharealike`).

---

## 1. Python & Frontend Dependencies

| Component | Purpose | Licence |
| :--- | :--- | :--- |
| **Pydantic** (`pydantic`) | Runtime schema validation and JSON serialisation | MIT Licence |
| **spaCy** (`spacy`) & **`en_core_web_sm`** | Local English Universal Dependencies parsing | MIT Licence |
| **LemmInflect** (`lemminflect`) | English morphological inflection and irregular detection | MIT Licence |
| **FastAPI** (`fastapi`), **Uvicorn** (`uvicorn`), **python-multipart** | StrangeLang Translate HTTP API and ASGI server | MIT / BSD Licence |
| **React**, **Vite**, **TypeScript** | Reusable StrangeLang Translate user interface | MIT / Apache-2.0 Licence |
| **Tauri v2**, `tauri-plugin-dialog`, `tauri-plugin-single-instance` | Native desktop application shell and OS file dialogs | MIT / Apache-2.0 Licence |
| **uv** (`astral-sh/uv`) & standalone **CPython 3.13** (`python-build-standalone`) | Bundled relocatable Python runtime and on-demand parser installer | MIT / Apache-2.0 & PSF Licence |
| **ONNX Runtime** (`onnxruntime`, `onnxruntime-directml`, `onnxruntime-gpu`) *(optional)* | Hardware-accelerated transformer parser execution | MIT Licence |

---

## 2. Typography & Visual Assets

### Alte DIN 1451 Mittelschrift (`din1451alt.ttf`)
* **Author:** Peter Wiegel (CAT Fonts, `https://www.peter-wiegel.de/`)
* **Usage:** Rendered raster `"SL"` application icon glyphs for the StrangeLang desktop applications.
* **Licence:** **SIL Open Font License 1.1 (OFL-1.1)**

### Andika (`Andika-Regular.woff2`, `Andika-Bold.woff2`, v7.000)
* **Author:** SIL International (`https://software.sil.org/andika/`)
* **Usage:** Bundled sans-serif IPA chart and UI glyph font (default for IPA pickers and phoneme tables; user-switchable via IPA Fonts settings).
* **Licence:** **SIL Open Font License 1.1 (OFL-1.1)**

### Gentium (`Gentium-Regular.woff2`, `Gentium-Italic.woff2`, v7.000)
* **Author:** SIL International (`https://software.sil.org/gentium/`)
* **Usage:** Bundled serif IPA transcription readout font (default for `/IPA/` readouts with tie bars, diacritics, and Chao tone ligatures; user-switchable via IPA Fonts settings).
* **Licence:** **SIL Open Font License 1.1 (OFL-1.1)**

---

## 3. Optional Linguistic Datasets

### Britfone (British English Pronunciation Dictionary v3.0.1)
* **Source:** Jose Llarena (`https://github.com/JoseLlarena/Britfone`, `britfone.main.3.0.1.csv`)
* **Licence:** **MIT Licence** (Copyright (c) 2016–2024 Jose Llarena)

### CMU Pronouncing Dictionary (`cmudict`, RP-adapted)
* **Source:** Speech Group, Carnegie Mellon University (`https://github.com/cmusphinx/cmudict`)
* **Licence:** **CMU Permissive / BSD-style Unrestricted Use** (Copyright (c) 1993–2015 Carnegie Mellon University)

### Princeton WordNet 3.0 Lexical & Hypernym Database (`moos/wordnet-db`)
* **Source:** Princeton WordNet 3.0 (`https://wordnet.princeton.edu/`, via `https://github.com/moos/wordnet-db`)
* **Licence:** **Princeton WordNet 3.0 Permissive Licence**

### Wiktionary / Kaikki English Pronunciation Data *(used only when a `.slang` pack permits `allow_sharealike`)*
* **Source:** Wiktionary contributors via Wiktextract / Kaikki.org (`https://kaikki.org/`)
* **Licence:** **Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)**
* **Policy Boundary:** Never pre-baked into the default container image; skipped completely whenever a `.slang` pack carries `dataset_licence_policy = "permissive_only"`.
