import path from "node:path";
import { pathToFileURL } from "node:url";
import { PresentationFile } from "@oai/artifact-tool";

const workspaceDir = process.cwd();
const skillDir = "C:/Users/User/.codex/plugins/cache/openai-primary-runtime/presentations/26.1130.10127/skills/presentations";
const candidatePath = path.join(workspaceDir, ".codex-deck-build", "face-studio-research-draft.pptx");
const finalPath = path.join(workspaceDir, "research-output", "face-studio-research-v18.pptx");
const { finalizePresentation } = await import(pathToFileURL(path.join(skillDir, "container_tools/artifact_tool_utils.mjs")).href);
const result = await finalizePresentation({
  workspaceDir,
  candidatePath,
  finalPath,
  pythonExecutable: "C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1130-87-0_26.1130.87.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe",
  integrityValidatorPath: path.join(skillDir, "container_tools/inspect_presentation_package_integrity.py"),
  layoutValidatorPath: path.join(skillDir, "container_tools/inspect_presentation_layout_geometry.py"),
  layoutArgs: ["--expected-slide-size-emu", "12192000,6858000", "--validate-bullet-geometry", "--cover-role", "cover"],
  requestedContentSlideCount: 8,
  requiredNativeTableOwnerSlides: [],
  requiredNativeChartOwnerSlides: [],
  fontPolicy: { basis: "default" },
  verifyArtifactToolImport: false,
  receiptPath: path.join(workspaceDir, ".codex-deck-build", "face-studio-research-v18-validation.json"),
});
console.log(JSON.stringify(result, null, 2));
