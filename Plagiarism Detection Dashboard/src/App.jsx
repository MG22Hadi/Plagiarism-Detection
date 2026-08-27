import { useState } from "react";
import InputForm from "./components/InputForm";
import ResultsDashboard from "./components/ResultsDashboard";
import "./App.css";

function App() {
  const [sourceText, setSourceText] = useState("");
  const [suspiciousText, setSuspiciousText] = useState("");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);

  const resetAnalysis = () => {
    setSourceText("");
    setSuspiciousText("");
    setResult(null);
  };

  return (
    <div className="app-container">
      {!result && (
        <InputForm
          sourceText={sourceText}
          setSourceText={setSourceText}
          suspiciousText={suspiciousText}
          setSuspiciousText={setSuspiciousText}
          loading={loading}
          setLoading={setLoading}
          setResult={setResult}
        />
      )}

      {!result && (
        <div className="empty-state">
          <h2>No Analysis Yet</h2>
          <p>Enter source and suspicious text to start plagiarism detection.</p>
        </div>
      )}

      {result && (
        <ResultsDashboard
          result={result}
          onReset={resetAnalysis}
        />
      )}
    </div>
  );
}

export default App;
