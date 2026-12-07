import { StrictMode, useRef, useState } from "react";
import type { FormEvent } from "react";
import { createRoot } from "react-dom/client";
import ReactMarkdown from "react-markdown";
import "./styles.css";

type Source = {
  question_number: string | null;
  answered_on: string | null;
  source_file: string;
  question_pages: number[];
  answer_pages: number[];
};

type Answer = {
  official_answer: string | null;
  ai_summary: string | null;
  sources: Source[];
  status: string;
  error?: string | null;
};

const API = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

const sampleQuestions = [
  "What initiatives are being taken to strengthen Gram Panchayats?",
  "How is e-GramSwaraj being implemented?",
  "What steps are being taken to improve Panchayat finances?",
];

async function ask(query: string): Promise<Answer> {
  const response = await fetch(`${API}/api/v1/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query }),
  });

  if (!response.ok) {
    throw new Error("The service could not process this request.");
  }

  return response.json();
}

function formatSummary(summary: string): string {
  return summary
    .replace(/\\r\\n/g, "\n")
    .replace(/\\n/g, "\n")
    .replace(/\r\n/g, "\n")
    .replace(/\s*\|\s*/g, "\n\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

function formatOfficialAnswer(answer: string): string {
  const normalized = answer
    .replace(/\\r\\n/g, "\n")
    .replace(/\\n/g, "\n")
    .replace(/\r\n/g, "\n");

  return normalized
    .split(/\n\s*\n/)
    .map((paragraph) => {
      const lines = paragraph
        .split("\n")
        .map((line) => line.trim())
        .filter(Boolean);

      if (!lines.length) return "";

      // Preserve line structure in likely tabular data.
      const isTable = lines.length >= 3 && (
        /State Name|Total Number|Year|202[0-9]-[0-9]{2}/i.test(paragraph) ||
        lines.filter((line) => (line.match(/\d+/g) || []).length >= 4).length >= 3
      );

      return isTable
        ? lines.join("\n")
        : lines.join(" ").replace(/\s+/g, " ").trim();
    })
    .filter(Boolean)
    .join("\n\n");
}

function App() {
  const [query, setQuery] = useState("");
  const [answer, setAnswer] = useState<Answer | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [copiedSection, setCopiedSection] = useState<"summary" | "official" | "">("");
  const requestId = useRef(0);

  const handleQueryChange = (value: string) => {
    requestId.current += 1;
    setQuery(value);
    setAnswer(null);
    setError("");
    setLoading(false);
  };

  const clearSearch = () => {
    handleQueryChange("");
  };

  const copyAnswer = async (
    content: string,
    section: "summary" | "official"
  ) => {
    try {
      await navigator.clipboard.writeText(content);
      setCopiedSection(section);
      window.setTimeout(() => setCopiedSection(""), 1800);
    } catch {
      setError("Unable to copy. Please try selecting the text manually.");
    }
  };

  const submit = async (event: FormEvent) => {
    event.preventDefault();

    const cleanQuery = query.trim();
    if (!cleanQuery) return;

    const currentRequest = ++requestId.current;
    setAnswer(null);
    setError("");
    setLoading(true);

    try {
      const result = await ask(cleanQuery);

      if (requestId.current === currentRequest) {
        setAnswer(result);
      }
    } catch (err) {
      if (requestId.current === currentRequest) {
        setError(
          err instanceof Error ? err.message : "Request failed."
        );
      }
    } finally {
      if (requestId.current === currentRequest) {
        setLoading(false);
      }
    }
  };

  return (
    <div className="shell">
      <header>
        <div className="eyebrow">
          RAJYA SABHA • MINISTRY OF PANCHAYATI RAJ
        </div>
        <h1>SANKALP — Parliamentary Q&A Intelligence System</h1>
        <p>
          Explore parliamentary questions, official answers and AI-driven insights.
        </p>

        <div className="header-features">
          <div className="header-feature">
            <span className="feature-icon">▤</span>
            <span>Official records</span>
          </div>
          <div className="header-feature">
            <span className="feature-icon">✧</span>
            <span>AI-powered insights</span>
          </div>
          <div className="header-feature">
            <span className="feature-icon">✓</span>
            <span>Traceable sources</span>
          </div>
        </div>
      </header>

      <main>
        <section className="search-card">
          <h2>Search parliamentary questions</h2>
          <p className="search-hint">
            Ask a question about Panchayati Raj policies, schemes or initiatives.
          </p>

          <form onSubmit={submit}>
            <div className="search-input-wrap">
              <input
                value={query}
                onChange={(event) => handleQueryChange(event.target.value)}
                placeholder="How is the government digitizing Panchayats?"
                aria-label="Search query"
              />

              {query && (
                <button
                  type="button"
                  className="clear-button"
                  onClick={clearSearch}
                  aria-label="Clear search"
                  title="Clear search"
                >
                  ×
                </button>
              )}
            </div>

            <button type="submit" disabled={loading || !query.trim()}>
              {loading ? "Searching…" : "Search"}
            </button>
          </form>

          <div className="sample-questions">
            <span className="sample-label">TRY ASKING</span>
            <div className="sample-question-list">
              {sampleQuestions.map((question) => (
                <button
                  type="button"
                  className="sample-question"
                  key={question}
                  onClick={() => handleQueryChange(question)}
                >
                  {question}
                </button>
              ))}
            </div>
          </div>

          {error && <p className="error">{error}</p>}
        </section>

        {loading && (
          <section className="panel loading">
            Searching parliamentary records and generating your answer…
          </section>
        )}

        {answer && (
          <>
            <section className="panel summary-panel">
              <div className="answer-panel-heading">
                <div className="label">AI SUMMARY</div>
                <button
                  type="button"
                  className="copy-button"
                  onClick={() =>
                    copyAnswer(
                      formatSummary(
                        answer.ai_summary ||
                        "AI summary is temporarily unavailable. The official answer is shown below."
                      ),
                      "summary"
                    )
                  }
                >
                  {copiedSection === "summary" ? "✓ Copied" : "Copy summary"}
                </button>
              </div>
              <div className="summary-content">
                <ReactMarkdown>
                  {formatSummary(
                    answer.ai_summary ||
                    "AI summary is temporarily unavailable. The official answer is shown below."
                  )}
                </ReactMarkdown>
              </div>
            </section>

            {answer.official_answer && (
              <section className="panel official-panel">
                <div className="answer-panel-heading">
                  <div className="label">OFFICIAL ANSWER</div>
                  <button
                    type="button"
                    className="copy-button"
                    onClick={() =>
                      copyAnswer(
                        formatOfficialAnswer(answer.official_answer!),
                        "official"
                      )
                    }
                  >
                    {copiedSection === "official" ? "✓ Copied" : "Copy answer"}
                  </button>
                </div>
                <pre>
                  {formatOfficialAnswer(answer.official_answer)}
                </pre>
              </section>
            )}

            {answer.status === "no_evidence" && (
              <section className="panel notice">
                No sufficiently relevant official evidence was found.
              </section>
            )}

            {answer.sources.map((source, index) => (
              <section
                className="source source-card"
                key={`${source.source_file}-${index}`}
              >
                <div className="source-topline">
                  <div className="label">SOURCE {index + 1}</div>
                  <span className="source-tag">Official document</span>
                </div>

                <h3>Question No. {source.question_number || "—"}</h3>

                <div className="source-details">
                  <div className="source-detail">
                    <span>ANSWERED ON</span>
                    <strong>{source.answered_on || "Not available"}</strong>
                  </div>
                  <div className="source-detail">
                    <span>DOCUMENT</span>
                    <strong className="source-filename">{source.source_file}</strong>
                  </div>
                </div>

                <div className="source-pages">
                  <div>
                    <span>Question pages</span>
                    <strong>{source.question_pages.join(", ") || "—"}</strong>
                  </div>
                  <div>
                    <span>Answer pages</span>
                    <strong>{source.answer_pages.join(", ") || "—"}</strong>
                  </div>
                </div>
              </section>
            ))}
          </>
        )}
      </main>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>
);
