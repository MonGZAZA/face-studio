import fs from "node:fs/promises";
import path from "node:path";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const W = 1280;
const H = 720;
const C = {
  navy: "#102A43", ink: "#17324D", muted: "#6B7C93", paper: "#F7F4EE",
  white: "#FFFFFF", coral: "#E76F51", teal: "#2A9D8F", gold: "#E9C46A",
  line: "#D7DEE8", pale: "#E8EEF3", salmon: "#FCE5DE",
};

function rect(slide, x, y, width, height, fill, rounded = false) {
  return slide.shapes.add({
    geometry: rounded ? "roundRect" : "rect",
    position: { left: x, top: y, width, height },
    fill,
    line: { style: "solid", fill: "none", width: 0 },
    ...(rounded ? { borderRadius: "rounded-2xl" } : {}),
  });
}

function text(slide, value, x, y, width, height, size = "18pt", color = C.ink, bold = false) {
  const shape = slide.shapes.add({
    geometry: "textbox",
    position: { left: x, top: y, width, height },
    fill: "none",
    line: { style: "solid", fill: "none", width: 0 },
  });
  shape.text = value;
  shape.text.style = { fontSize: size, color, bold, typeface: "Arial" };
  return shape;
}

function rule(slide, x, y, width, color = C.coral, height = 3) {
  return rect(slide, x, y, width, height, color);
}

function footer(slide, number, source) {
  text(slide, String(number).padStart(2, "0"), 72, 680, 36, 18, "11pt", C.muted, true);
  text(slide, source, 132, 680, 1060, 18, "10pt", C.muted, false);
}

function heading(slide, kicker, title, subtitle, dark = false) {
  const titleColor = dark ? C.white : C.navy;
  const subColor = dark ? "#B8C7D9" : C.muted;
  text(slide, kicker.toUpperCase(), 72, 42, 650, 18, "11pt", dark ? C.gold : C.coral, true);
  text(slide, title, 72, 70, 1120, 70, "27pt", titleColor, true);
  if (subtitle) text(slide, subtitle, 72, 150, 1080, 34, "15pt", subColor, false);
}

function notes(slide, body) {
  slide.speakerNotes.text = body;
}

function bar(slide, label, value, max, x, y, width, color, valueLabel, labelColor = C.ink) {
  text(slide, label, x, y - 2, 230, 24, "14pt", labelColor, true);
  rect(slide, x + 240, y, width, 24, C.pale, true);
  rect(slide, x + 240, y, Math.max(8, width * value / max), 24, color, true);
  text(slide, valueLabel, x + 240 + width + 18, y - 2, 120, 24, "14pt", color, true);
}

async function main() {
  const workspaceDir = process.cwd();
  const buildDir = path.join(workspaceDir, ".codex-deck-build");
  const outputDir = path.join(workspaceDir, "research-output");
  await fs.mkdir(buildDir, { recursive: true });
  await fs.mkdir(outputDir, { recursive: true });

  const presentation = Presentation.create({ slideSize: { width: W, height: H } });

  // 1. Cover
  {
    const s = presentation.slides.add();
    s.background.fill = C.navy;
    rect(s, 0, 0, W, H, C.navy);
    rect(s, 822, 0, 458, H, C.coral);
    rect(s, 872, 86, 342, 548, "#F8B39E", true);
    rect(s, 914, 126, 258, 468, C.navy, true);
    text(s, "FACE\nSTUDIO", 946, 174, 200, 88, "25pt", C.white, true);
    text(s, "scan-supervised\nratio correction", 946, 292, 210, 60, "16pt", C.gold, true);
    rule(s, 946, 388, 164, C.gold, 3);
    text(s, "Research presentation", 72, 84, 520, 28, "15pt", C.gold, true);
    text(s, "Accurate facial ratios\nfrom five phone photos", 72, 158, 680, 150, "43pt", C.white, true);
    text(s, "A cross-view endpoint correction method for reducing landmark drift before measurement", 72, 344, 650, 62, "19pt", "#D9E2EC", false);
    text(s, "Face Studio · research branch · AST-Face and real-photo transfer", 72, 610, 700, 22, "12pt", "#D9E2EC", false);
    text(s, "21 DEC 2026", 72, 648, 220, 20, "11pt", C.gold, true);
    notes(s, "Notes\n\nOpen with the research question: can the same five ordinary photos produce more accurate anatomical ratios when the system learns cross-view endpoint drift?\n\nSources\n\nFace Studio research branch; AST-Face registered-mesh benchmark.");
  }

  // 2. Motivation
  {
    const s = presentation.slides.add(); s.background.fill = C.paper;
    heading(s, "01 · motivation", "A plausible mesh can still produce the wrong ratio", "The application measures geometry, so visual quality alone is not an adequate test.");
    rect(s, 72, 206, 520, 356, C.white, true);
    text(s, "CURRENT PIPELINE", 100, 232, 260, 18, "11pt", C.coral, true);
    text(s, "2D landmarks", 104, 282, 170, 28, "18pt", C.navy, true); rect(s, 286, 296, 72, 3, C.muted); text(s, "canonical 3D lift", 378, 282, 180, 28, "18pt", C.navy, true);
    rect(s, 180, 360, 250, 2, C.muted); text(s, "align", 288, 344, 60, 24, "13pt", C.muted, false);
    text(s, "nasal width", 144, 420, 150, 24, "16pt", C.ink, true); text(s, "÷", 310, 412, 34, 34, "24pt", C.coral, true); text(s, "inner-eye width", 360, 420, 170, 24, "16pt", C.ink, true);
    text(s, "reported ratio", 236, 494, 180, 28, "18pt", C.teal, true);
    rect(s, 638, 206, 570, 356, "#F1E8DD", true);
    text(s, "MEASURED FAILURE MODE", 668, 232, 300, 18, "11pt", C.coral, true);
    text(s, "Landmark drift is structured", 668, 278, 470, 32, "24pt", C.navy, true);
    text(s, "Yaw, identity, crop and visibility shift the four ratio endpoints differently across views.", 668, 332, 470, 60, "17pt", C.ink, false);
    rule(s, 668, 430, 450, C.coral, 3);
    text(s, "AST-Face baseline", 668, 460, 180, 20, "13pt", C.muted, true);
    text(s, "5.214 mm", 668, 492, 180, 42, "31pt", C.coral, true);
    text(s, "mean vertex error", 860, 502, 200, 20, "13pt", C.muted, false);
    footer(s, 2, "Source: Face Studio research benchmark, AST-Face registered meshes");
    notes(s, "Notes\n\nThe baseline lifts sparse 2D landmarks into a canonical 3D face. The dominant error is systematic shape and depth bias, not just random detector noise.\n\nSources\n\nAST-Face single-image benchmark outputs in research-data and RESEARCH_EXECUTIVE_SUMMARY.md.");
  }

  // 3. Related work
  {
    const s = presentation.slides.add(); s.background.fill = C.paper;
    heading(s, "02 · related work", "The gap is endpoint correction for five ordinary views", "Existing methods improve reconstruction, but do not target this ratio protocol.");
    const xs = [72, 452, 832];
    const heads = ["Metric face priors", "Dense multi-view geometry", "Our measurement gap"];
    const bodies = [
      "MICA\nidentity features for metric shape\n\nPixel3DMM\nUV and normal evidence before FLAME fitting",
      "FaceLift · 3D-aware landmarks\n\nVGGTFace / RealDenseFace · dense geometry\n\nGLVD · keypoint-guided vertex refinement\n\nDF-MVR · three-view fusion*",
      "Five ordinary photos\nscan-defined nasal and inner-eye endpoints\n\nheld-out ratio error\nwith cross-view drift correction",
    ];
    for (let i = 0; i < 3; i += 1) {
      rect(s, xs[i], 218, 320, 330, i === 2 ? C.salmon : C.white, true);
      text(s, heads[i].toUpperCase(), xs[i] + 24, 246, 270, 20, "11pt", i === 2 ? C.coral : C.teal, true);
      text(s, bodies[i], xs[i] + 24, 294, 270, 190, i === 1 ? "14.5pt" : "16pt", C.navy, false);
    }
    rule(s, 72, 594, 1136, C.coral, 3);
    text(s, "Positioning", 72, 612, 120, 20, "13pt", C.coral, true);
    text(s, "Contribution: endpoint correction + fair evaluation.", 206, 610, 920, 26, "16pt", C.ink, false);
    footer(s, 3, "Sources: MICA · Pixel3DMM · FaceLift · VGGTFace · RealDenseFace · GLVD · literature review");
    text(s, "* screened; exact run requires licensed BFM09 and Pixel-Face assets", 72, 648, 700, 16, "10pt", C.muted, false);
    notes(s, "Notes\n\nThe literature provides strong priors and multi-view consistency mechanisms. GLVD adds keypoint-guided vertex refinement, but its trained weights and preprocessing are not public in this worktree. The missing combination is scan-defined endpoint correction and held-out ratio error for five ordinary images. DF-MVR was screened with its official checkpoints, but exact inference remains blocked by the licensed BFM09 asset, POSIX shared-memory dependency and private Pixel-Face layout.\n\nSources\n\nLITERATURE_GAP.md, LITERATURE_SEARCH_LOG.md, GLVD_REPRODUCTION_STATUS.md and DF_MVR_REPRODUCTION_STATUS.md, with linked papers.");
  }

  // 4. Method
  {
    const s = presentation.slides.add(); s.background.fill = C.navy;
    heading(s, "03 · method", "Correct the endpoints before calculating the ratio", "The model learns a 3D offset from the residual pattern shared by five views.", true);
    const xs = [112, 350, 588, 826, 1064];
    for (let i = 0; i < 5; i += 1) {
      rect(s, xs[i], 232, 130, 170, "#193B59", true);
      text(s, `view ${i + 1}`, xs[i] + 24, 252, 80, 18, "11pt", C.gold, true);
      rect(s, xs[i] + 42, 294, 46, 50, C.coral, true); text(s, "A", xs[i] + 58, 305, 20, 24, "16pt", C.white, true);
      rect(s, xs[i] + 54, 362, 22, 12, C.gold, true);
    }
    rect(s, 176, 446, 870, 2, C.gold);
    text(s, "residuals", 120, 470, 120, 22, "16pt", C.gold, true); text(s, "mean · median · spread · visibility · yaw", 270, 470, 500, 22, "16pt", C.white, false);
    rect(s, 176, 532, 870, 3, C.coral);
    text(s, "scan-supervised ridge head", 220, 556, 300, 24, "18pt", C.white, true); text(s, "→ 3D endpoint offsets", 700, 556, 300, 24, "18pt", C.gold, true);
    text(s, "p* = p + Δp", 500, 630, 240, 34, "24pt", C.white, true);
    footer(s, 4, "Method: permutation-invariant five-view endpoint correction; subject-disjoint training");
    notes(s, "Notes\n\nThe correction operates on the four anatomical endpoints, rather than multiplying the final ratio by a scalar. The five-view feature summary is permutation-invariant so the result does not depend on arbitrary image order.\n\nSources\n\nRESEARCH_PAPER_DRAFT.md, Section 3.");
  }

  // 5. Evaluation protocol
  {
    const s = presentation.slides.add(); s.background.fill = C.paper;
    heading(s, "04 · evaluation", "Every method sees the same five-photo cases", "Subject-disjoint splits prevent the other views of the same person from leaking into training.");
    rect(s, 72, 208, 1136, 120, C.navy, true);
    text(s, "TRAINING SUBJECTS", 104, 238, 240, 20, "11pt", C.gold, true);
    for (let i = 0; i < 7; i += 1) rect(s, 360 + i * 62, 244, 42, 28, i < 5 ? C.teal : C.coral, true);
    text(s, "held-out subject", 850, 238, 180, 20, "11pt", C.gold, true); rect(s, 1048, 244, 42, 28, C.coral, true);
    const labels = ["Geometry", "Endpoints", "Ratios", "Transfer"];
    const details = ["mean vertex error\nnose / eyes / lower face", "millimetre offset error\nper anatomical point", "MAPE, median, p90\npaired bootstrap interval", "Pan Shot + Multiface\nfailures remain visible"];
    for (let i = 0; i < 4; i += 1) { const x = 72 + i * 286; rect(s, x, 388, 258, 170, C.white, true); text(s, labels[i].toUpperCase(), x + 20, 416, 210, 18, "11pt", C.coral, true); text(s, details[i], x + 20, 456, 210, 58, "16pt", C.navy, false); }
    footer(s, 5, "Protocol: AST-Face 98 subjects, five detector samples, seven subject folds; identical manifests for dense baselines");
    notes(s, "Notes\n\nThe unit of splitting is the subject, not the image. We report both controlled registered-mesh geometry and ratio error, then test transfer to real-photo cohorts.\n\nSources\n\nRESEARCH_COMPLETION_AUDIT.md and statistical benchmark outputs.");
  }

  // 6. Controlled result
  {
    const s = presentation.slides.add(); s.background.fill = C.paper;
    heading(s, "05 · controlled result", "Shape correction removes most AST-Face bias", "The gain appears in both surface geometry and the ratio used by the application.");
    text(s, "MEAN VERTEX ERROR", 72, 206, 300, 18, "11pt", C.coral, true);
    bar(s, "Landmark lift", 5.214, 5.5, 72, 264, 560, C.coral, "5.214 mm");
    bar(s, "Population mean", 1.917, 5.5, 72, 332, 560, C.gold, "1.917 mm");
    bar(s, "Learned correction", 1.616, 5.5, 72, 400, 560, C.teal, "1.616 mm");
    rect(s, 750, 228, 458, 280, C.navy, true);
    text(s, "69.0%", 790, 268, 250, 70, "46pt", C.gold, true);
    text(s, "lower mean vertex error", 792, 344, 300, 28, "18pt", C.white, true);
    rule(s, 792, 400, 300, C.coral, 3);
    text(s, "22.14% → 5.02%", 792, 432, 350, 34, "25pt", C.white, true);
    text(s, "pooled ratio MAPE", 792, 476, 250, 22, "15pt", "#B8C7D9", false);
    footer(s, 6, "Source: AST-Face registered-mesh and ratio benchmarks; all numbers subject-held-out");
    notes(s, "Notes\n\nThis is the strongest controlled evidence. The correction reduces the mean vertex error from 5.214 mm to 1.616 mm and the pooled ratio MAPE from 22.14% to 5.02%.\n\nSources\n\nRESEARCH_EXECUTIVE_SUMMARY.md, AST-Face single-image geometry and ratio sections.");
  }

  // 7. Dense benchmark
  {
    const s = presentation.slides.add(); s.background.fill = C.paper;
    heading(s, "06 · benchmark", "UVFaceFusion is the strongest raw five-photo baseline", "Calibration improves it on AST-Face, but calibration alone is not the proposed research contribution.");
    text(s, "FIVE-PHOTO AST-FACE MAPE", 72, 204, 360, 18, "11pt", C.coral, true);
    bar(s, "Face Studio replay", 14.214, 16, 72, 260, 520, C.muted, "14.214%");
    bar(s, "VGGTFace", 27.343, 30, 72, 328, 520, C.coral, "27.343%");
    bar(s, "UVFaceFusion", 6.565, 30, 72, 396, 520, C.gold, "6.565%");
    bar(s, "UV + fold calibration", 3.211, 30, 72, 464, 520, C.teal, "3.211%");
    rect(s, 760, 246, 448, 286, C.white, true);
    text(s, "Interpretation", 792, 278, 200, 24, "17pt", C.navy, true);
    text(s, "The dense prior is a useful baseline. The paper's novelty comes from learning endpoint drift and testing transfer, rather than from reporting a calibrated UV score.", 792, 326, 360, 116, "17pt", C.ink, false);
    rule(s, 792, 472, 330, C.coral, 3);
    text(s, "same 97-subject manifest", 792, 494, 300, 22, "14pt", C.coral, true);
    footer(s, 7, "Source: frozen five-photo AST-Face dense benchmark; matched Face Studio coverage n=96");
    notes(s, "Notes\n\nUVFaceFusion is the strongest raw baseline on the frozen AST-Face render benchmark. Its training-fold calibration reaches 3.211% MAPE, but this is a control and not sufficient novelty for the paper.\n\nSources\n\nDENSE_FACE_BENCHMARK.md, FINAL_COMPARISON.md and research-data/dense-benchmark outputs.");
  }

  // 8. Transfer and failure
  {
    const s = presentation.slides.add(); s.background.fill = C.navy;
    heading(s, "07 · transfer", "A UV-origin audit changes the external result", "Corrected 13-subject studio pilot; local patches are promising but unconfirmed.", true);
    text(s, "REALDENSEFACE-AVA256 MAPE", 72, 206, 360, 18, "11pt", C.gold, true);
    bar(s, "Face Studio (n=11)", 12.643, 35, 72, 264, 470, C.muted, "12.643%", "#FFFFFF");
    bar(s, "UVFaceFusion", 7.545, 35, 72, 332, 470, C.coral, "7.545%", "#FFFFFF");
    bar(s, "VGGTFace", 13.318, 35, 72, 400, 470, C.teal, "13.318%", "#FFFFFF");
    bar(s, "AST endpoint transfer", 8.824, 35, 72, 468, 470, C.gold, "8.824%", "#FFFFFF");
    rect(s, 730, 246, 478, 320, "#193B59", true);
    text(s, "What the result supports", 764, 278, 380, 24, "18pt", C.gold, true);
    text(s, "UVFaceFusion vs Face Studio: -4.82 pp; CI crosses zero.\n\nTarget-trained ridge: 6.11% vs 7.55%; CI crosses zero.\n\nPatch vs UVFaceFusion: -0.17 pp; CI crosses zero.\n\nPan Shot patch: 25.89% vs Face Studio 16.34%.", 764, 330, 405, 175, "15pt", C.white, false);
    footer(s, 8, "Source: corrected UV-origin reference; 13-subject studio pilot");
    notes(s, "Notes\n\nThe first UV transfer put purported eye points below the alar points in all 65 views. Flipping v restores their order and reduces mean distance to RTMPose proxies from 74.78 px to 23.83 px. Corrected UVFaceFusion MAPE is 7.545%; VGGTFace is 13.318%; Face Studio is 12.643% on 11 cases. The target-trained ridge reaches 6.107% but its paired interval crosses zero. A local patch refiner reaches 7.374%, only 0.171 pp below UVFaceFusion, also with a wide interval crossing zero. It transfers poorly to Pan Shot (25.889%). Moment alignment has a paired interval crossing zero; shrinkage and selective correction worsen raw; Huber/blend do not beat ridge.\n\nSources\n\nREALDENSEFACE_ENDPOINT_MAPPING_AUDIT.md and corrected research-data outputs.");
  }

  // 9. Contribution and next experiment
  {
    const s = presentation.slides.add(); s.background.fill = C.paper;
    heading(s, "08 · conclusion", "Claim a correction protocol, not a solved reconstruction problem", "The method is specific, measurable, and ready for a larger real-phone validation study.");
    rect(s, 72, 220, 520, 300, C.navy, true);
    text(s, "DEFENSIBLE CONTRIBUTION", 104, 252, 360, 18, "11pt", C.gold, true);
    text(s, "Scan-supervised\ncross-view endpoint correction", 104, 300, 420, 78, "28pt", C.white, true);
    text(s, "No target adaptation model is adopted yet", 104, 446, 420, 44, "14pt", "#B8C7D9", false);
    rect(s, 638, 220, 570, 300, C.white, true);
    text(s, "NEXT EXPERIMENT", 670, 252, 240, 18, "11pt", C.coral, true);
    text(s, "Collect real phone views and metric scans", 670, 296, 470, 54, "20pt", C.navy, true);
    text(s, "Freeze five views per subject. Mark four endpoints on the scan. Report fixed-frame endpoint error, ratio MAPE, p90 error, and transfer across capture conditions.", 670, 370, 470, 82, "16pt", C.ink, false);
    text(s, "That experiment determines whether the method is publishable beyond AST-Face.", 670, 486, 450, 24, "14pt", C.teal, true);
    footer(s, 9, "Source: research completion audit and paper draft; external scan validation remains outstanding");
    notes(s, "Notes\n\nEnd with the narrow claim. The method improves controlled AST-Face geometry. Corrected RealDenseFace LOSO and patch candidates have intervals crossing zero; few-shot results remain near raw UVFaceFusion, and phone transfer is poor. Moment alignment has a paired interval crossing zero; shrinkage/selective worsen raw and Huber/blend do not beat ridge. A real-phone, metric-scan cohort with independently mapped endpoints is the decisive next experiment.\n\nSources\n\nRESEARCH_COMPLETION_AUDIT.md, RESEARCH_PAPER_DRAFT.md and REALDENSEFACE_ENDPOINT_MAPPING_AUDIT.md.");
  }

  for (const [index, slide] of presentation.slides.items.entries()) {
    const stem = `slide-${String(index + 1).padStart(2, "0")}`;
    const png = await presentation.export({ slide, format: "png", scale: 1 });
    await fs.writeFile(path.join(buildDir, `${stem}.png`), new Uint8Array(await png.arrayBuffer()));
  }
  const montage = await presentation.export({ format: "webp", montage: true });
  await fs.writeFile(path.join(buildDir, "montage.webp"), new Uint8Array(await montage.arrayBuffer()));
  const draft = path.join(buildDir, "face-studio-research-draft.pptx");
  const pptx = await PresentationFile.exportPptx(presentation);
  await pptx.save(draft);
  console.log(JSON.stringify({ draft, buildDir, slides: presentation.slides.items.length }));
}

main().catch((error) => { console.error(error); process.exitCode = 1; });
