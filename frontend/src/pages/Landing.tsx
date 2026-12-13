import { Link } from "react-router-dom";
import { FileText, Image as ImageIcon, Film } from "lucide-react";
import { Button } from "@/components/ui/button";
import { VerdictSpectrum } from "@/components/VerdictSpectrum";
import { EngineStateLabel } from "@/components/EngineState";
import { useModelsStatus } from "@/hooks/queries";
import type { Modality } from "@/types/api";

const ENGINES: { m: Modality; icon: typeof FileText; title: string; body: string; to: string; cta: string }[] = [
  {
    m: "text",
    icon: FileText,
    title: "News articles",
    body: "Splits an article into individual claims, searches the live web for each one, and judges every claim against the sources it actually retrieved.",
    to: "/text",
    cta: "Verify an article",
  },
  {
    m: "image",
    icon: ImageIcon,
    title: "Images",
    body: "A ResNet50 classifier with attention and a noise-residual branch estimates whether a face image is real or generated, and shows where it looked.",
    to: "/image",
    cta: "Check an image",
  },
  {
    m: "video",
    icon: Film,
    title: "Videos",
    body: "Samples short runs of consecutive frames, follows them through time with a bidirectional GRU, and scores how manipulated the faces appear.",
    to: "/video",
    cta: "Check a video",
  },
];

const STEPS = [
  ["Submit", "Paste text or drop a file. Several items can go in together."],
  ["Route", "The server checks the input and sends it to the matching engine. Nothing is mixed between engines."],
  ["Analyse", "Each engine runs its own trained model or evidence pipeline. Long jobs report progress as they go."],
  ["Report", "You get the finding, the evidence behind it, the model's confidence and its limitations, with a downloadable report."],
];

function Flow({ steps }: { steps: string[] }) {
  return (
    <ol className="mt-4 space-y-0">
      {steps.map((s, i) => (
        <li key={i} className="relative pl-6 text-[15px] leading-snug">
          <span className="absolute left-0 top-[7px] size-2.5 rounded-full border-2 border-ink bg-surface" aria-hidden />
          {i < steps.length - 1 && <span className="absolute left-[4px] top-[16px] h-[calc(100%-4px)] w-0.5 bg-rule-strong" aria-hidden />}
          <span className="block pb-3">{s}</span>
        </li>
      ))}
    </ol>
  );
}

export default function Landing() {
  const { data: status } = useModelsStatus();
  const metrics = status?.video.recorded_metrics;

  return (
    <div>
      {          }
      <section className="mx-auto grid max-w-7xl gap-12 px-4 pb-16 pt-14 sm:px-6 lg:grid-cols-[minmax(0,1.05fr)_minmax(0,1fr)] lg:pt-20">
        <div>
          <h1 className="text-[2.75rem] font-bold leading-[1.02] tracking-[-0.035em] sm:text-[4.25rem]">Evidence before verdicts.</h1>
          <p className="mt-6 max-w-[56ch] text-lg text-ink-2">
            The Multi-Modal Fake Content Detection and Verification System checks news articles, images and videos with three separate
            detectors. Each result shows how it was reached and what it cannot tell you.
          </p>
          <div className="mt-8 flex flex-wrap gap-3">
            <Button asChild size="lg">
              <Link to="/dashboard">Start analysing</Link>
            </Button>
            <Button asChild size="lg" variant="secondary">
              <Link to="/models">See model status</Link>
            </Button>
          </div>
        </div>
        <div className="rounded-2xl border border-rule bg-surface p-6 sm:p-8">
          <h2 className="text-xl font-semibold">Nine verdicts, not two</h2>
          <p className="mt-2 text-[15px] text-ink-2">
            A news article is rarely all true or all false. The text engine judges each claim separately, and a claim it cannot check is
            reported as unverifiable, never as fake.
          </p>
          <div className="mt-6">
            <VerdictSpectrum />
          </div>
        </div>
      </section>

      {             }
      <section className="border-y border-rule bg-surface">
        <div className="mx-auto grid max-w-7xl md:grid-cols-3">
          {ENGINES.map((e, i) => (
            <div key={e.m} className={`flex flex-col px-4 py-10 sm:px-6 ${i > 0 ? "border-t border-rule md:border-l md:border-t-0" : ""}`}>
              <e.icon className="size-6 text-ink-2" aria-hidden />
              <h3 className="mt-4 text-2xl font-semibold tracking-[-0.01em]">{e.title}</h3>
              <p className="mt-2 flex-1 text-[15px] text-ink-2">{e.body}</p>
              <div className="mt-6 flex flex-wrap items-center justify-between gap-3">
                <Button asChild variant="secondary">
                  <Link to={e.to}>{e.cta}</Link>
                </Button>
                <EngineStateLabel status={status?.[e.m as "text" | "image" | "video"]} />
              </div>
            </div>
          ))}
        </div>
      </section>

      {                  }
      <section className="mx-auto max-w-7xl px-4 py-16 sm:px-6">
        <h2 className="text-[2rem] font-semibold tracking-[-0.02em]">How a submission is handled</h2>
        <ol className="mt-8 grid gap-8 sm:grid-cols-2 lg:grid-cols-4">
          {STEPS.map(([t, d], i) => (
            <li key={t} className="border-t-2 border-ink pt-4">
              <span className="tabular text-sm text-ink-3">Step {i + 1}</span>
              <h3 className="mt-1 text-lg font-semibold">{t}</h3>
              <p className="mt-1 text-[15px] text-ink-2">{d}</p>
            </li>
          ))}
        </ol>
        <p className="mt-8 max-w-[75ch] text-[15px] text-ink-2">
          The three engines report different kinds of numbers: evidence-based confidence for claims, a sigmoid probability for images, and a
          calibrated suspicion score for videos. They are never averaged into one score, because no model was trained to combine them.
        </p>
      </section>

      {                  }
      <section className="border-t border-rule bg-surface-2/50">
        <div className="mx-auto max-w-7xl px-4 py-16 sm:px-6">
          <h2 className="text-[2rem] font-semibold tracking-[-0.02em]">What runs inside each engine</h2>
          <div className="mt-8 grid gap-6 lg:grid-cols-3">
            <div className="rounded-xl border border-rule bg-surface p-6">
              <h3 className="text-lg font-semibold">Evidence-based text verification</h3>
              <p className="mt-1 text-sm text-ink-3">Python, Pydantic, Tavily search, Gemini or OpenAI</p>
              <Flow
                steps={[
                  "Validate the pasted English article",
                  "Extract individual claims with a language model",
                  "Write verify and challenge queries per claim",
                  "Search the live web and extract the chosen pages",
                  "Classify each source as supporting, contradicting or context",
                  "Assign one of nine verdicts with a confidence and reasons",
                  "Check every citation against the retrieved text",
                ]}
              />
            </div>
            <div className="rounded-xl border border-rule bg-surface p-6">
              <h3 className="text-lg font-semibold">ResNet50 + CBAM + SRM image detector</h3>
              <p className="mt-1 text-sm text-ink-3">PyTorch, 224×224 input, ImageNet normalisation</p>
              <Flow
                steps={[
                  "RGB stream: ResNet50 backbone to a 2048×7×7 feature map",
                  "CBAM channel and spatial attention, then global pooling",
                  "Noise stream: three fixed SRM high-pass filters and a small CNN (256 features)",
                  "Fuse 2304 features: LayerNorm, dropout, two dense layers",
                  "Sigmoid probability; 0.5 separates real from fake",
                  "Grad-CAM on the last ResNet stage explains the decision",
                ]}
              />
            </div>
            <div className="rounded-xl border border-rule bg-surface p-6">
              <h3 className="text-lg font-semibold">EfficientNetV2B0 + BiGRU video detector</h3>
              <p className="mt-1 text-sm text-ink-3">TensorFlow / Keras, trained on FaceForensics++ C23</p>
              <Flow
                steps={[
                  "Read metadata, sample 3 clips of 4 segments × 4 consecutive frames",
                  "Crop one face box per video and resize frames to 224×224",
                  "EfficientNetV2B0 per frame with mean, std and mid-block pooling",
                  "Add temporal differences and local inconsistency features",
                  "Bidirectional GRU with attention pooling over time",
                  "Per-frame head × attention, averaged over clips, against a 0.691 threshold",
                ]}
              />
            </div>
          </div>
        </div>
      </section>

      {                                        }
      <section className="mx-auto grid max-w-7xl gap-12 px-4 py-16 sm:px-6 lg:grid-cols-2">
        <div>
          <h2 className="text-[2rem] font-semibold tracking-[-0.02em]">What you can do</h2>
          <ul className="mt-6 space-y-4 text-[15px]">
            {[
              ["Read the evidence, not just the label", "Supporting and contradicting sources are quoted word for word, with links, publishers and dates."],
              ["See where a model looked", "Grad-CAM heatmaps for images and suspicious frames; temporal attention for video, shown separately."],
              ["Follow long jobs", "Video and text analyses run in the background with live progress, so you can leave the page and come back."],
              ["Keep a record", "Every analysis is stored with its model version and can be reopened, downloaded or deleted."],
              ["Know when a model is missing", "If a checkpoint or API key is absent, the site says so instead of inventing a result."],
            ].map(([t, d]) => (
              <li key={t} className="grid grid-cols-[18px_1fr] gap-3">
                <span className="mt-2 size-2 rounded-full bg-ink" aria-hidden />
                <span>
                  <span className="font-semibold">{t}.</span> <span className="text-ink-2">{d}</span>
                </span>
              </li>
            ))}
          </ul>
        </div>
        <div className="rounded-2xl border border-rule bg-surface p-6 sm:p-8">
          <h2 className="text-xl font-semibold">Recorded evaluation of the video model</h2>
          <p className="mt-2 text-[15px] text-ink-2">
            Results from the training notebook, on its own test data. They describe that setting, not accuracy on any video you upload.
          </p>
          {metrics ? (
            <table className="mt-5 w-full text-[15px]">
              <thead>
                <tr className="border-b border-rule text-left text-sm text-ink-2">
                  <th className="py-2 font-medium">Test set</th>
                  <th className="py-2 font-medium">ROC-AUC</th>
                  <th className="py-2 font-medium">F1</th>
                  <th className="py-2 font-medium">Bal. acc.</th>
                </tr>
              </thead>
              <tbody>
                <tr className="border-b border-rule">
                  <td className="py-2.5 pr-3">
                    FaceForensics++ C23, same domain
                    <span className="block text-xs text-ink-3">{metrics.in_domain.n} videos, identity-disjoint split</span>
                  </td>
                  <td className="tabular">{metrics.in_domain.roc_auc.toFixed(4)}</td>
                  <td className="tabular">{metrics.in_domain.f1.toFixed(4)}</td>
                  <td className="tabular">{metrics.in_domain.balanced_accuracy.toFixed(4)}</td>
                </tr>
                <tr>
                  <td className="py-2.5 pr-3">
                    Celeb-DF, unseen dataset
                    <span className="block text-xs text-ink-3">{metrics.cross_dataset.n} videos</span>
                  </td>
                  <td className="tabular">{metrics.cross_dataset.roc_auc.toFixed(4)}</td>
                  <td className="tabular">{metrics.cross_dataset.f1.toFixed(4)}</td>
                  <td className="tabular">{metrics.cross_dataset.balanced_accuracy.toFixed(4)}</td>
                </tr>
              </tbody>
            </table>
          ) : (
            <p className="mt-5 text-sm text-ink-3">Connect the backend to load the recorded figures.</p>
          )}
          <p className="mt-4 text-sm text-ink-3">
            The drop on Celeb-DF is the honest measure of how the model handles footage unlike its training data. The image notebook and the text
            module ship no held-out benchmark, so no accuracy figures are claimed for them.
          </p>
        </div>
      </section>
    </div>
  );
}
