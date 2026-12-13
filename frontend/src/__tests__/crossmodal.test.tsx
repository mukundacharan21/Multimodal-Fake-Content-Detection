import { render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { CrossModalResultView } from "@/components/results/CrossModalResultView";
import { StageProgress, CROSS_STAGES } from "@/components/StageProgress";
import { api } from "@/services/api";
import type { AnalysisRecord, CrossModalResult, JobStatusResponse } from "@/types/api";
import mismatch from "./fixtures/crossmodal_mismatch.json";
import notCompared from "./fixtures/crossmodal_not_compared.json";
import partial from "./fixtures/crossmodal_partial.json";

                                                                                              
                                                       
const rec = (x: unknown) => x as AnalysisRecord<CrossModalResult>;
const view = (x: unknown) =>
  render(
    <MemoryRouter>
      <CrossModalResultView record={rec(x)} />
    </MemoryRouter>,
  );

describe("CrossModalResultView", () => {
  it("shows three separate assessments and no combined score", () => {
    view(mismatch);
    const strip = screen.getByText("Three separate findings").closest("div")!;
    expect(within(strip).getByText("Article factuality")).toBeInTheDocument();
    expect(within(strip).getByText("Image authenticity")).toBeInTheDocument();
    expect(within(strip).getByText("Article-image relationship")).toBeInTheDocument();
    expect(screen.getAllByText("Mismatch").length).toBeGreaterThan(0);
    expect(screen.queryByText(/combined score|overall probability|fused/i)).toBeNull();
    expect(screen.getByText("Possible out-of-context image")).toBeInTheDocument();
  });

  it("renders the claim-to-image table with the four required columns", () => {
    view(partial);
    for (const h of ["Article claim", "Visual evidence", "Comparison result", "Explanation"]) {
      expect(screen.getByRole("columnheader", { name: h })).toBeInTheDocument();
    }
    expect(screen.getByText("Partially supports")).toBeInTheDocument();
    expect(screen.getByText(/Adjusted from/)).toBeInTheDocument();
                                                        
    expect(screen.getAllByText("Does not show this").length).toBeGreaterThan(0);
  });

  it("keeps the text pipeline's citations and links", () => {
    view(mismatch);
    const links = screen.getAllByRole("link").map((a) => a.getAttribute("href"));
    expect(links.some((h) => h?.startsWith("https://"))).toBe(true);
  });

  it("says plainly when the comparison could not be completed", () => {
    view(notCompared);
    expect(screen.getByText("The comparison could not be completed.")).toBeInTheDocument();
    expect(screen.getByText("No comparison is available for this analysis")).toBeInTheDocument();
    expect(screen.queryByRole("columnheader", { name: "Comparison result" })).toBeNull();
    expect(screen.getAllByText("Not compared").length).toBeGreaterThan(0);
                                                                    
    expect(screen.getByText(/not a substitute for visual understanding/)).toBeInTheDocument();
  });
});

describe("StageProgress", () => {
  it("shows four separate indicators with their own state", () => {
    const job = {
      job_id: "j", analysis_id: "j", modality: "crossmodal", status: "processing", created_at: "2026-12-04T10:00:00Z",
      progress: {
        stage: "text", percent: 40, message: "",
        stages: {
          text: { label: "", status: "running", percent: 35, message: "Searching" },
          authenticity: { label: "", status: "done", percent: 100, message: "" },
          visual: { label: "", status: "unavailable", percent: 100, message: "No vision model" },
          comparison: { label: "", status: "pending", percent: 0, message: "" },
        },
      },
    } as JobStatusResponse;
    render(<StageProgress job={job} />);
    const bars = screen.getAllByRole("progressbar");
    expect(bars).toHaveLength(4);
    expect(CROSS_STAGES.map((s) => s.label)).toEqual([
      "Article claim verification",
      "Image authenticity detection",
      "Visual content understanding",
      "Cross-modal comparison",
    ]);
    expect(bars[0]).toHaveAttribute("aria-valuenow", "35");
    expect(screen.getByText("Unavailable")).toBeInTheDocument();
    expect(screen.getByText("Waiting")).toBeInTheDocument();
  });
});

describe("api.analyzeCrossModal", () => {
  it("posts the article and the image as multipart form data", async () => {
    const calls: [string, RequestInit | undefined][] = [];
    globalThis.fetch = vi.fn(async (url: string, init?: RequestInit) => {
      calls.push([url, init]);
      return new Response(JSON.stringify({ job_id: "a", analysis_id: "a" }), { status: 202, headers: { "content-type": "application/json" } });
    }) as unknown as typeof fetch;
    const file = new File([new Uint8Array([1, 2, 3])], "photo.jpg", { type: "image/jpeg" });
    await api.analyzeCrossModal("Article text here", file);
    const [url, init] = calls[0];
    expect(url).toBe("/api/v1/analyze/cross-modal");
    const body = init?.body as FormData;
    expect(body.get("article")).toBe("Article text here");
    expect((body.get("image") as File).name).toBe("photo.jpg");
  });
});
