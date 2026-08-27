import { useState } from "react";
import { motion } from "framer-motion";
import { FileText, Upload, X } from "lucide-react";
import {
  analyzePdf,
  analyzeDocument,
  transformAnalyzeDocumentResult,
  transformAnalyzePdfResult,
} from "../services/plagiarismService";

const formatFileSize = (bytes) => {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
};

const PdfDropZone = ({
  id,
  title,
  description,
  file,
  setFile,
  selectPdf,
  clearPdfError,
}) => {
  const handleDrop = (event) => {
    event.preventDefault();
    selectPdf(event.dataTransfer.files[0], setFile);
  };

  return (
    <div className="pdf-field">
      <h2>{title}</h2>
      <p>{description}</p>

      <label
        className={`pdf-drop-zone ${file ? "has-file" : ""}`}
        htmlFor={id}
        onDragOver={(event) => event.preventDefault()}
        onDrop={handleDrop}
      >
        <input
          id={id}
          type="file"
          accept="application/pdf,.pdf"
          onChange={(event) => {
            selectPdf(event.target.files[0], setFile);
            event.target.value = "";
          }}
        />

        {file ? (
          <>
            <FileText aria-hidden="true" />
            <strong>{file.name}</strong>
            <span>{formatFileSize(file.size)}</span>
            <span className="pdf-replace-text">Click or drop to replace</span>
          </>
        ) : (
          <>
            <Upload aria-hidden="true" />
            <strong>Drag &amp; drop your PDF here</strong>
            <span>or click to browse files</span>
            <span className="pdf-file-type">PDF only</span>
          </>
        )}
      </label>

      {file && (
        <button
          className="pdf-remove-button"
          type="button"
          aria-label={`Remove ${title}`}
          onClick={() => {
            setFile(null);
            clearPdfError();
          }}
        >
          <X size={16} aria-hidden="true" />
          Remove file
        </button>
      )}
    </div>
  );
};

const InputForm = ({
  sourceText,
  setSourceText,
  suspiciousText,
  setSuspiciousText,
  setResult,
  loading,
  setLoading,
}) => {
  const [error, setError] = useState(null);
  const [inputMode, setInputMode] = useState("text");
  const [suspiciousPdf, setSuspiciousPdf] = useState(null);
  const [sourcePdf, setSourcePdf] = useState(null);
  const [pdfError, setPdfError] = useState(null);
  const [pdfMessage, setPdfMessage] = useState(null);

  const selectPdf = (file, setFile) => {
    setPdfError(null);
    setPdfMessage(null);

    if (!file) return;

    if (file.type !== "application/pdf") {
      setPdfError("Please select a PDF file.");
      return;
    }

    setFile(file);
  };

  const handleSubmit = async () => {
    if (loading) return;

    setError(null);
    setPdfError(null);
    setPdfMessage(null);

    if (inputMode === "pdf" && (!suspiciousPdf || !sourcePdf)) {
      setPdfError("Please select both PDF files.");
      return;
    }

    setLoading(true);

    try {
      const transformedResult = inputMode === "pdf"
        ? transformAnalyzePdfResult(
            await analyzePdf({
              suspicious_pdf: suspiciousPdf,
              source_pdf: sourcePdf,
            })
          )
        : transformAnalyzeDocumentResult(
            await analyzeDocument({
              suspicious_text: suspiciousText,
              source_text: sourceText,
            }),
            suspiciousText
          );

      setResult(transformedResult);
    } catch (err) {
      const message =
        err?.response?.data?.error ||
        err?.message ||
        "Failed to analyze document.";
      if (inputMode === "pdf") {
        setPdfError(message);
      } else {
        setError(message);
      }
    } finally {
      setLoading(false);
    }
  };

  return (
    <>
      <div className="hero-section">
        <div className="hero-badge">
          AI Powered Detection
        </div>

        <h1 className="hero-title">
          Advanced Plagiarism
          <span> Detection Platform</span>
        </h1>

        <p className="hero-description">
          Compare documents, detect suspicious content,
          and visualize matching passages with
          precision highlighting.
        </p>

        <div className="stats-grid">
          <div className="stat-box">
            <h3>99%</h3>
            <p>Detection Accuracy</p>
          </div>

          <div className="stat-box">
            <h3>Fast</h3>
            <p>Analysis Engine</p>
          </div>

          <div className="stat-box">
            <h3>AI</h3>
            <p>Similarity Matching</p>
          </div>
        </div>
      </div>

      <motion.div
        className="form-card"
        initial={{ opacity: 0, y: 30 }}
        animate={{ opacity: 1, y: 0 }}
      >
        <h1 className="dashboard-title">
          Plagiarism Detection Dashboard
        </h1>

        <p className="dashboard-subtitle">
          Analyze suspicious content and detect
          plagiarism with AI-powered matching.
        </p>

        <div className="input-mode-selector" role="group" aria-label="Input mode">
          <button
            type="button"
            className={inputMode === "text" ? "active" : ""}
            aria-pressed={inputMode === "text"}
            onClick={() => setInputMode("text")}
          >
            Text Input
          </button>
          <button
            type="button"
            className={inputMode === "pdf" ? "active" : ""}
            aria-pressed={inputMode === "pdf"}
            onClick={() => setInputMode("pdf")}
          >
            PDF Files
          </button>
        </div>

        {inputMode === "text" ? (
          <div className="text-input-fields">
            <label htmlFor="source-text">Source Document</label>
            <textarea
              id="source-text"
              placeholder="Source Text..."
              value={sourceText}
              onChange={(e) =>
                setSourceText(e.target.value)
              }
            />

            <label htmlFor="suspicious-text">Suspicious Document</label>
            <textarea
              id="suspicious-text"
              placeholder="Suspicious Text..."
              value={suspiciousText}
              onChange={(e) =>
                setSuspiciousText(e.target.value)
              }
            />
          </div>
        ) : (
          <div className="pdf-input-grid">
            <PdfDropZone
              id="suspicious-pdf"
              title="Suspicious PDF"
              description="Document to check for matching content"
              file={suspiciousPdf}
              setFile={setSuspiciousPdf}
              selectPdf={selectPdf}
              clearPdfError={() => setPdfError(null)}
            />
            <PdfDropZone
              id="source-pdf"
              title="Source PDF"
              description="Original document used for comparison"
              file={sourcePdf}
              setFile={setSourcePdf}
              selectPdf={selectPdf}
              clearPdfError={() => setPdfError(null)}
            />
          </div>
        )}

        <div className="detection-config" aria-label="Fixed detection configuration">
          <h2>Detection Method: Fusion</h2>
          <div className="detection-config-grid">
            <span>XGBoost Threshold: 80%</span>
            <span>Fine-Tuned Threshold: 0.47</span>
            <span>XGBoost Weight: 30%</span>
            <span>Fine-Tuned Weight: 70%</span>
            <span>Fusion Threshold: 0.495</span>
          </div>
          <p>These backend settings are fixed and informational only.</p>
        </div>

        {inputMode === "text" ? (
          <button
            disabled={loading}
            onClick={handleSubmit}
          >
            {loading
              ? "Checking..."
              : "Check for Plagiarism"}
          </button>
        ) : (
          <button
            type="button"
            disabled={loading || !suspiciousPdf || !sourcePdf}
            onClick={handleSubmit}
          >
            {loading ? "Checking..." : "Check for Plagiarism"}
          </button>
        )}

        {inputMode === "text" && error && (
          <p className="error-message">{error}</p>
        )}
        {inputMode === "pdf" && pdfError && (
          <p className="error-message" role="alert">{pdfError}</p>
        )}
        {inputMode === "pdf" && pdfMessage && (
          <p className="pdf-message" role="status">{pdfMessage}</p>
        )}
      </motion.div>
    </>
  );
};

export default InputForm;
