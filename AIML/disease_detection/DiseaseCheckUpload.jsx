// Example React component for CropWise client (Vite + Tailwind).
// Drop into client/src/components/ and route it wherever fits your dashboard.
// Talks to /disease-api/predict (set up via the vite.config.js proxy in README).

import { useState } from "react";

export default function DiseaseCheckUpload() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleFileChange = (e) => {
    const selected = e.target.files[0];
    if (!selected) return;
    setFile(selected);
    setPreview(URL.createObjectURL(selected));
    setResult(null);
    setError(null);
  };

  const handleSubmit = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch("/disease-api/predict", {
        method: "POST",
        body: formData,
      });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Prediction failed");
      }
      const data = await res.json();
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="max-w-md mx-auto p-4 bg-white rounded-xl shadow">
      <h2 className="text-lg font-semibold mb-3">Check Crop Disease</h2>

      <input
        type="file"
        accept="image/*"
        onChange={handleFileChange}
        className="mb-3 block w-full text-sm"
      />

      {preview && (
        <img
          src={preview}
          alt="Leaf preview"
          className="w-full h-48 object-cover rounded-lg mb-3"
        />
      )}

      <button
        onClick={handleSubmit}
        disabled={!file || loading}
        className="w-full bg-green-600 text-white py-2 rounded-lg disabled:opacity-50"
      >
        {loading ? "Analyzing..." : "Analyze Leaf"}
      </button>

      {error && <p className="text-red-600 text-sm mt-3">{error}</p>}

      {result && (
        <div className="mt-4 border-t pt-3">
          <p className="font-medium">
            {result.top_prediction.crop} — {result.top_prediction.condition}
          </p>
          <p className="text-sm text-gray-500">
            Confidence: {result.top_prediction.confidence}%
          </p>
          <p className="text-sm mt-2">{result.advice}</p>
        </div>
      )}
    </div>
  );
}
