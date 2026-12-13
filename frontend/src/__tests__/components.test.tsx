import { render, screen } from "@testing-library/react";
import { ScoreScale } from "@/components/ScoreScale";
import { VerdictChip, BinaryVerdict } from "@/components/VerdictBadge";
import { api, ApiError } from "@/services/api";

describe("ScoreScale", () => {
  it("shows the value and the threshold", () => {
    render(<ScoreScale value={0.224} threshold={0.691} lowLabel="real" highLabel="manipulated" valueLabel="suspicion score" />);
    expect(screen.getByText("threshold 0.691")).toBeInTheDocument();
    expect(screen.getByText("suspicion score 0.224")).toBeInTheDocument();
  });
});

describe("verdict badges", () => {
  it("never shows colour alone", () => {
    render(<VerdictChip verdict="CONTRADICTED" />);
    expect(screen.getByText("Contradicted")).toBeInTheDocument();
    render(<BinaryVerdict label="MANIPULATED" />);
    expect(screen.getByText("Manipulated")).toBeInTheDocument();
  });
});

describe("api client", () => {
  it("turns structured backend errors into ApiError", async () => {
    globalThis.fetch = vi.fn(async () =>
      new Response(JSON.stringify({ error: { code: "MODEL_UNAVAILABLE", message: "Checkpoint missing" } }), {
        status: 503,
        headers: { "content-type": "application/json" },
      }),
    ) as unknown as typeof fetch;
    await expect(api.modelsStatus()).rejects.toMatchObject({ code: "MODEL_UNAVAILABLE", status: 503 });
    await expect(api.modelsStatus()).rejects.toBeInstanceOf(ApiError);
  });
  it("reports an unreachable backend clearly", async () => {
    globalThis.fetch = vi.fn(async () => {
      throw new TypeError("Failed to fetch");
    }) as unknown as typeof fetch;
    await expect(api.health()).rejects.toMatchObject({ code: "NETWORK_ERROR" });
  });
});
