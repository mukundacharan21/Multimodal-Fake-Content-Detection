import { Link } from "react-router-dom";
import { Page } from "@/layouts/AppShell";
import { Button } from "@/components/ui/button";

export default function NotFound() {
  return (
    <Page className="py-24">
      <h1 className="text-4xl font-semibold tracking-[-0.02em]">This page does not exist</h1>
      <p className="mt-3 text-lg text-ink-2">The link may be old, or the analysis may have been deleted.</p>
      <div className="mt-8 flex gap-3">
        <Button asChild>
          <Link to="/dashboard">Go to the dashboard</Link>
        </Button>
        <Button asChild variant="secondary">
          <Link to="/history">Open history</Link>
        </Button>
      </div>
    </Page>
  );
}
