import type { ArticleFactualityVerdict, ImageAuthenticityVerdict, ImageClaimRelation, Modality, RelationshipVerdict, Verdict } from "@/types/api";

                                                                               
                                                                                              
export const VERDICTS: { key: Verdict; label: string; color: string; symbol: string; meaning: string }[] = [
  { key: "SUPPORTED", label: "Supported", color: "#1b8a3a", symbol: "✔", meaning: "Reliable, relevant evidence sufficiently confirms the claim." },
  { key: "MOSTLY_SUPPORTED", label: "Mostly supported", color: "#6aa84f", symbol: "✔", meaning: "The central assertion is correct, with relatively minor inaccuracies or omissions." },
  { key: "PARTIALLY_TRUE", label: "Partially true", color: "#c98a00", symbol: "◐", meaning: "Some parts are supported while others are contradicted or unsupported." },
  { key: "MISLEADING", label: "Misleading", color: "#d9661f", symbol: "⚠", meaning: "Technically accurate, but presented in a way that omits important context." },
  { key: "CONTRADICTED", label: "Contradicted", color: "#c62828", symbol: "✘", meaning: "Strong, reliable evidence directly conflicts with the claim." },
  { key: "OUTDATED", label: "Outdated", color: "#4a6fa5", symbol: "◷", meaning: "Was accurate in an earlier context but is no longer current." },
  { key: "DISPUTED", label: "Disputed", color: "#7b3fa0", symbol: "⇄", meaning: "Credible sources genuinely conflict and the evidence cannot resolve it." },
  { key: "UNVERIFIABLE", label: "Unverifiable", color: "#6b6b6b", symbol: "?", meaning: "Not enough reliable evidence was retrieved. This does not mean the claim is false." },
  { key: "OPINION_PREDICTION", label: "Opinion or prediction", color: "#1f6fd0", symbol: "✎", meaning: "An opinion, judgement, speculation or prediction, so it is not checked as a fact." },
];

export const VERDICT_BY_KEY = Object.fromEntries(VERDICTS.map((v) => [v.key, v])) as Record<Verdict, (typeof VERDICTS)[number]>;

export const MODALITY_META: Record<Modality, { label: string; noun: string; path: string; color: string }> = {
  text: { label: "Text verification", noun: "Article", path: "/text", color: "var(--mod-text)" },
  image: { label: "Image detection", noun: "Image", path: "/image", color: "var(--mod-image)" },
  video: { label: "Video detection", noun: "Video", path: "/video", color: "var(--mod-video)" },
  crossmodal: { label: "Cross-modal verification", noun: "Article + image", path: "/cross-modal", color: "var(--mod-cross)" },
};

export function binaryTone(label?: string | null): "bad" | "good" | "neutral" {
  if (label === "FAKE" || label === "MANIPULATED") return "bad";
  if (label === "REAL") return "good";
  return "neutral";
}

export const RELATIONSHIP_LABEL: Record<string, string> = {
  supports: "Supports",
  contradicts: "Contradicts",
  provides_context: "Context",
  neutral_or_inconclusive: "Inconclusive",
};

                                                                                        
export type Tone = "good" | "bad" | "warn" | "info" | "neutral";
export interface VerdictMeta {
  label: string;
  tone: Tone;
  symbol: string;
  meaning: string;
}

export const FACTUALITY_META: Record<ArticleFactualityVerdict, VerdictMeta> = {
  TRUE: { label: "True", tone: "good", symbol: "✔", meaning: "Every checked factual claim is supported by the retrieved evidence." },
  MOSTLY_TRUE: { label: "Mostly true", tone: "good", symbol: "✔", meaning: "Most checked claims are supported." },
  MIXED: { label: "Mixed", tone: "warn", symbol: "◐", meaning: "Supported claims are mixed with unsupported, misleading or contradicted ones." },
  MOSTLY_FALSE: { label: "Mostly false", tone: "bad", symbol: "✘", meaning: "Several checked claims are contradicted or misleading." },
  FALSE: { label: "False", tone: "bad", symbol: "✘", meaning: "The checked claims are contradicted by the evidence." },
  UNVERIFIABLE: { label: "Unverifiable", tone: "neutral", symbol: "?", meaning: "Too few claims could be checked to judge the article." },
};

export const AUTHENTICITY_META: Record<ImageAuthenticityVerdict, VerdictMeta> = {
  LIKELY_REAL: { label: "Likely real", tone: "good", symbol: "✔", meaning: "No strong sign of manipulation. Not proof of provenance." },
  LIKELY_MANIPULATED: { label: "Likely manipulated", tone: "bad", symbol: "✘", meaning: "The classifier indicates possible manipulation." },
  INCONCLUSIVE: { label: "Inconclusive", tone: "warn", symbol: "?", meaning: "Too close to the classifier's threshold to call." },
};

export const RELATIONSHIP_META: Record<RelationshipVerdict, VerdictMeta> = {
  MATCH: { label: "Match", tone: "good", symbol: "✔", meaning: "The visual contents are consistent with the relevant article descriptions." },
  PARTIAL_MATCH: { label: "Partial match", tone: "warn", symbol: "◐", meaning: "Some aspects match, but important details remain unsupported or inconsistent." },
  MISMATCH: { label: "Mismatch", tone: "bad", symbol: "✘", meaning: "The image depicts something materially unrelated to the article or contradicts its central visual description." },
  INSUFFICIENT_EVIDENCE: { label: "Insufficient evidence", tone: "neutral", symbol: "?", meaning: "The image does not contain enough information to establish whether it is related to the article." },
  AMBIGUOUS: { label: "Ambiguous", tone: "info", symbol: "⇄", meaning: "The available evidence supports more than one reasonable interpretation." },
};

const NOT_COMPARED: VerdictMeta = {
  label: "Not compared",
  tone: "neutral",
  symbol: "–",
  meaning: "Visual understanding did not complete, so the image was not compared with the article.",
};

export function relationshipMeta(v?: RelationshipVerdict | null): VerdictMeta {
  return (v && RELATIONSHIP_META[v]) || NOT_COMPARED;
}

export const RELATION_META: Record<ImageClaimRelation, VerdictMeta> = {
  SUPPORTS: { label: "Supports", tone: "good", symbol: "✔", meaning: "Visible and consistent with the claim." },
  PARTIALLY_SUPPORTS: { label: "Partially supports", tone: "warn", symbol: "◐", meaning: "Some elements visible; specifics cannot be confirmed." },
  CONTRADICTS: { label: "Contradicts", tone: "bad", symbol: "✘", meaning: "Something visible is incompatible with the claim." },
  NOT_SHOWN: { label: "Does not show this", tone: "neutral", symbol: "–", meaning: "The image does not show what the claim is about." },
  CANNOT_DETERMINE: { label: "Cannot be determined", tone: "info", symbol: "?", meaning: "Too unclear to say." },
};

export const FLAG_LABEL: Record<string, string> = {
  possible_out_of_context_image: "Possible out-of-context image",
  possible_manipulated_image: "Possible manipulated image",
  article_claims_contradicted: "Article claims contradicted",
  article_partly_unsupported: "Article partly unsupported",
  comparison_not_completed: "Comparison not completed",
};
