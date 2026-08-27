const BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

const handleResponse = async (response) => {
  const data = await response.json();

  if (!response.ok) {
    const validationMessage = Array.isArray(data?.detail)
      ? data.detail.map((item) => item.msg).filter(Boolean).join("; ")
      : data?.detail;
    const errorMessage = data?.error || validationMessage || response.statusText;
    throw new Error(errorMessage || "API request failed.");
  }

  return data;
};

export const analyzeDocument = async ({ suspicious_text, source_text }) => {
  const response = await fetch(`${BASE_URL}/analyze-document`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      suspicious_text,
      source_text,
    }),
  });

  return handleResponse(response);
};

export const analyzePdf = async ({ suspicious_pdf, source_pdf }) => {
  if (!suspicious_pdf || !source_pdf) {
    throw new Error("Please select both PDF files.");
  }

  const formData = new FormData();
  formData.append("suspicious_pdf", suspicious_pdf);
  formData.append("source_pdf", source_pdf);

  let response;
  try {
    response = await fetch(`${BASE_URL}/analyze-pdf`, {
      method: "POST",
      body: formData,
    });
  } catch {
    throw new Error("The plagiarism analysis service is currently unavailable.");
  }

  return handleResponse(response);
};

export const transformAnalyzeDocumentResult = (
  apiResult,
  suspiciousText
) => {
  if (!apiResult || apiResult.success !== true) {
    const error = apiResult?.error ||
      "Unexpected backend response format.";
    throw new Error(error);
  }

  const passages = apiResult.passages || [];
  const matches = apiResult.matches || [];

  const detected_passages = passages.map((passage) => {
    const matchesInPassage = matches.filter(
      (match) =>
        match.start_char >= passage.start_char &&
        match.end_char <= passage.end_char
    );

    const fusionScores = matchesInPassage
      .map((match) => match.fusion_score)
      .filter((score) => typeof score === "number");
    const similarity_score = fusionScores.length
      ? fusionScores.reduce((sum, score) => sum + score, 0) / fusionScores.length
      : typeof passage.score === "number"
        ? passage.score
        : 0;

    return {
      start_index: passage.start_char,
      end_index: passage.end_char,
      similarity_score,
    };
  });

  return {
    plagiarism_percentage: Number(apiResult.plagiarism_percentage) || 0,
    suspicious_full_text: suspiciousText || "",
    detected_passages,
  };
};

export const transformAnalyzePdfResult = (apiResult) => {
  if (
    !apiResult ||
    apiResult.success !== true ||
    typeof apiResult.suspicious_text !== "string" ||
    !Array.isArray(apiResult.passages)
  ) {
    throw new Error("Unexpected backend response format.");
  }

  const suspiciousText = apiResult.suspicious_text;

  return {
    plagiarism_percentage: Number(apiResult.plagiarism_percentage) || 0,
    suspicious_full_text: suspiciousText,
    detected_passages: apiResult.passages.map((passage) => ({
      start_index: passage.start_char,
      end_index: passage.end_char,
      similarity_score:
        typeof passage.average_score === "number"
          ? passage.average_score
          : typeof passage.score === "number"
            ? passage.score
            : 0,
    })),
  };
};
