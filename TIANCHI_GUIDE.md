# Tianchi 532537 Quick Submission Guide / 参赛提交速查

Target competition: Second International Engineering Intelligence Competition, CAD+ Track, Engineering Drawing Vector Reconstruction (PNG2SVG), Race ID `532537` (`https://tianchi.aliyun.com/competition/entrance/532537`).
赛题：第二届国际工程智能大赛 - 工程智能图模 CAD+ 赛道：工程图纸矢量重建（PNG2SVG），赛题 ID `532537`。

## Key Rules Verified from Tianchi API / 核心规则摘要

- Host: Arcplus Group (华建集团), prize pool 50,000 RMB pre-tax for `532537` (1st: 25,000, 2nd: 15,000, 3rd: 10,000). Open to all teams (`needStudent: False`, team size 1-5).
- Timeline: prelim opened `2026-11-30` (eval opened `2026-12-15`), prelim deadline `2027-02-15 23:59:59`, top 10 advance. Semifinal code package due `2027-02-26`; closed intranet eval runs `2027-02-16` to `2027-03-11` (domestic LLM API provided inside air-gapped network).
- Datasets: `AI4E-2026-sample-png2svg.zip` (`001`-`010`, with `reference.svg`) and `AI4E-2026-preliminary-png2svg.zip` (`001`-`020`, input only).
- Daily limit: 3 submissions per day per team, max 100 MB ZIP.
- Scoring weights (100 pts/drawing, arithmetic mean across 20 prelim drawings): 40% vector primitive matching F1 (4 px tolerance), 30% semantic macro-F1 across union of target classes appearing in reference or submission, 20% text-stripped rendering consistency F1 (4 px tolerance), 10% character-level text recognition and localization F1 (`6B25` and `6Φ25` accepted as equivalent).
- Zero-point violations: invalid XML, missing `xmlns="http://www.w3.org/2000/svg"`, mismatched `width`/`height`/`viewBox` vs input PNG, embedded `<image>` or external resource links.
- Geometry constraints: only `<line>`, single equal-radius arc `<path>`, `<circle>`, and `<text>`. Do not put `transform` on `<g>`; put `transform="rotate(...)"` directly on `<text>` (never in `style`).

## 60-Second Workflow (English)

1. Install locally:

```bash
git clone https://github.com/baijl9924/png2svg-cad-agent.git
cd png2svg-cad-agent
pip install -e ".[cv,rapidocr]"
```

2. Sanity check on the 10 public samples (`AI4E-2026-sample-png2svg.zip`):

```bash
unzip AI4E-2026-sample-png2svg.zip -d ./data/sample
png2svg batch --in-dir ./data/sample --out-dir ./out/sample
png2svg eval --pred ./out/sample/001.svg --ref ./data/sample/001/reference.svg --png ./data/sample/001/input/drawing.png
```

3. Generate prelim outputs and flat-root ZIP (`001.svg`..`020.svg` directly at ZIP root, no nested folder):

```bash
unzip AI4E-2026-preliminary-png2svg.zip -d ./data/prelim
png2svg batch --in-dir ./data/prelim --out-dir ./out/prelim --zip ./submission.zip
```

4. Verify ZIP structure before uploading:

```bash
python3 -c "import zipfile; z=zipfile.ZipFile('submission.zip'); names=sorted(z.namelist()); print(len(names), names[:5], names[-5:]); assert all('/' not in n for n in names)"
```

If you run an external OCR/VLM step (for example Qwen-VL or PaddleOCR on your GPU), export one JSON file per drawing (`001.json`..`020.json`) containing `[{"text": "...", "x": ..., "y": ..., "font_size": ..., "angle_deg": 0}]` and pass `--ocr-dir ./ocr_json` to `png2svg batch`.

For the semifinal closed intranet (`2027-02-26`), pass `--flat` only if you want root-level primitives without `<g>` wrappers, and plug your intranet LLM/VLM client into the `SemanticRefiner` protocol in `src/png2svg_cad/semantics.py` to refine furniture, plumbing fixtures, and rebar annotations.

## 60 秒提交流程（中文）

1. 安装依赖（如无 GPU/OCR 需求，可只装 `pip install -e ".[cv]"`）：

```bash
git clone https://github.com/baijl9924/png2svg-cad-agent.git
cd png2svg-cad-agent
pip install -e ".[cv,rapidocr]"
```

2. 在 10 题公开样题上自测（核对图元、语义宏 F1 与文字定位）：

```bash
unzip AI4E-2026-sample-png2svg.zip -d ./data/sample
png2svg batch --in-dir ./data/sample --out-dir ./out/sample
png2svg eval --pred ./out/sample/001.svg --ref ./data/sample/001/reference.svg --png ./data/sample/001/input/drawing.png
```

3. 批量生成 20 道初赛题结果并打包根目录扁平 ZIP（`001.svg` 至 `020.svg` 直接位于 ZIP 根目录，不能套文件夹）：

```bash
unzip AI4E-2026-preliminary-png2svg.zip -d ./data/prelim
png2svg batch --in-dir ./data/prelim --out-dir ./out/prelim --zip ./submission.zip
```

4. 上传前核查压缩包结构与校验结果：

```bash
python3 -c "import zipfile; z=zipfile.ZipFile('submission.zip'); names=sorted(z.namelist()); print(len(names), names[:5], names[-5:]); assert all('/' not in n for n in names)"
```

如需接入本地 OCR 或复赛内网大模型接口，可先生成每题的 `001.json` 至 `020.json` 文字框结果并通过 `--ocr-dir` 传入，也可实现 `src/png2svg_cad/semantics.py` 中的 `SemanticRefiner` 协议进一步细化家具、洁具及钢筋语义标签。
