import { createFileRoute, Link, useNavigate } from "@tanstack/react-router";
import { useEffect, useState } from "react";
import { SiteNav } from "@/components/site-nav";
import { clearPendingUpload, getPendingUpload } from "@/lib/uploadState";

export const Route = createFileRoute("/analyzing")({
  component: AnalyzingPage,
  head: () => ({ meta: [{ title: "Analyzing MRI Scan — NeuroClear" }] }),
});

const STAGES = [
  "Validating MRI file, metadata, and XAI method",
  "Loading PyTorch weights and optional SHAP background",
  "Computing CN, MCI, AD probabilities and explanation output",
];

function AnalyzingPage() {
  const navigate = useNavigate();
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [retryCount, setRetryCount] = useState(0);
  const [isRetrying, setIsRetrying] = useState(false);

  useEffect(() => {
    const pending = sessionStorage.getItem("neuroclear_pending");
        const pendingUpload = getPendingUpload();
        if (!pending || !pendingUpload?.file || !pendingUpload.meta) {
          navigate({ to: "/upload" });
          return;
        }

        const submitToAPI = async () => {
          try {
            const meta = pendingUpload.meta;
            setIsRetrying(true);
            setError(null);
            setProgress(0);

            // Simulate progress while waiting for API
            let p = 0;
            const progressInterval = setInterval(() => {
              p += 3;
              setProgress(Math.min(p, 95));
            }, 150);

            const formData = new FormData();
            formData.append("file", pendingUpload.file, meta.fileName);
            formData.append("age", String(meta.age));
            formData.append("gender", meta.gender);
            formData.append("xai_method", meta.xai);

            const defaultApiUrl = "http://localhost:5000";
            const configuredApiUrl = import.meta.env.VITE_API_URL || defaultApiUrl;
            const apiCandidates = [configuredApiUrl];
            if (configuredApiUrl.includes("localhost")) {
              apiCandidates.push(configuredApiUrl.replace("localhost", "127.0.0.1"));
            }
            if (configuredApiUrl.includes("127.0.0.1")) {
              apiCandidates.push(configuredApiUrl.replace("127.0.0.1", "localhost"));
            }

            let response: Response | null = null;
            let lastError: Error | null = null;
            for (const API_URL of [...new Set(apiCandidates)]) {
              try {
                console.log('Calling API at:', `${API_URL}/predict`);
                response = await fetch(`${API_URL}/predict`, {
                  method: "POST",
                  body: formData,
                });
                break;
              } catch (err) {
                lastError = err instanceof Error ? err : new Error(String(err));
                console.warn(`API request failed for ${API_URL}:`, lastError.message);
              }
            }

            if (!response) {
              throw lastError ?? new Error("Could not reach the backend server.");
            }

            if (!response.ok) {
              const errorData = await response.json().catch(() => null);
              throw new Error(errorData?.error || `API error: ${response.status}`);
            }

            const result = await response.json();
            clearInterval(progressInterval);
            setProgress(100);

            // Store result and navigate
            sessionStorage.setItem("neuroclear_result", JSON.stringify(result));
            sessionStorage.removeItem("neuroclear_pending");
            clearPendingUpload();

            setTimeout(() => navigate({ to: "/result" }), 400);
          } catch (err) {
            let errorMsg = "Unknown error occurred";
            if (err instanceof TypeError && err.message === 'Failed to fetch') {
              errorMsg = "Cannot reach the backend server. Make sure it's running on port 5000.";
            } else if (err instanceof Error) {
              errorMsg = err.message;
            }
            setError(errorMsg);
            console.error("API Error:", err);
          } finally {
            setIsRetrying(false);
          }
        };

    submitToAPI();
  }, [navigate, retryCount]);

  const stageIdx = Math.min(STAGES.length - 1, Math.floor((progress / 100) * STAGES.length));

  if (error) {
    return (
      <div className="min-h-screen">
        <SiteNav />
        <main className="grid place-items-center px-6 py-24">
          <div className="w-full max-w-xl rounded-3xl border border-rose-200 bg-rose-50 p-10 text-center shadow-soft">
            <h1 className="mb-2 text-3xl font-bold text-rose-900">Analysis Failed</h1>
            <p className="mb-6 text-rose-700">{error}</p>
            <div className="flex flex-wrap justify-center gap-3">
              <button
                type="button"
                onClick={() => setRetryCount((count) => count + 1)}
                className="inline-block rounded-lg border border-rose-300 bg-rose-100 px-6 py-2 font-semibold text-rose-900 hover:bg-rose-200"
              >
                Retry
              </button>
              <Link to="/upload" className="inline-block rounded-lg border border-rose-300 bg-white px-6 py-2 font-semibold text-rose-900 hover:bg-rose-50">
                Change Input
              </Link>
            </div>
          </div>
        </main>
      </div>
    );
  }

  return (
    <div className="min-h-screen">
      <SiteNav />
      <main className="grid place-items-center px-6 py-24">
        <div className="w-full max-w-xl rounded-3xl border border-border/60 bg-card p-10 text-center shadow-soft">
          <div className="relative mx-auto mb-8 size-32">
            <div className="absolute inset-0 rounded-full border-2 border-clinical-100" />
            <div className="absolute inset-0 animate-spin rounded-full border-2 border-transparent border-t-clinical-700" />
            <div className="absolute inset-3 grid place-items-center rounded-full bg-clinical-100">
              <div className="size-6 animate-pulse rounded-sm bg-clinical-700" />
            </div>
          </div>
          <h1 className="mb-2 text-3xl font-bold text-clinical-900">Analyzing MRI Scan</h1>
          <p className="mb-8 text-muted-foreground">
            The backend is validating the upload, preparing the MRI tensor, and running the model plus the selected XAI module.
          </p>
          <div className="mb-2 h-2 w-full overflow-hidden rounded-full bg-clinical-100">
            <div className="h-full bg-clinical-700 transition-all duration-100" style={{ width: `${progress}%` }} />
          </div>
          <p className="mb-8 font-mono text-xs text-muted-foreground">{progress}% — Stage {stageIdx + 1}/3</p>
          <ul className="space-y-2 text-left text-sm">
            {STAGES.map((s, i) => (
              <li key={s} className={`flex items-start gap-3 ${i <= stageIdx ? "text-clinical-900" : "text-muted-foreground"}`}>
                <span className={`mt-1.5 size-2 shrink-0 rounded-full ${i <= stageIdx ? "bg-clinical-700" : "bg-border"}`} />
                {s}
              </li>
            ))}
          </ul>
        </div>
      </main>
    </div>
  );
}
