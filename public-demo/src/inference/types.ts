import type { RuleGroup } from "../chess/encoder.ts";

export interface ModelEntry {
  readonly id: string;
  readonly name: string;
  readonly subtitle?: string;
  readonly file: string;
  readonly weightsNonzero: number;
  readonly weightsTotal?: number;
  readonly onnxBytes?: number;
  readonly dtype?: "fp16" | "fp32";
  readonly game: "chess" | "chess-marks";
  readonly ruleFeatures: readonly RuleGroup[];
  readonly hasMarks: boolean;
  readonly architecture?: string;
}

export interface ModelManifest {
  readonly version: number;
  readonly defaultModelId: string;
  readonly models: readonly ModelEntry[];
}
