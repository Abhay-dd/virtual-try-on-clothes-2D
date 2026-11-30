import React, { useState } from "react";
import {
  ArrowRight,
  Check,
  Download,
  LoaderCircle,
  RefreshCw,
  Shirt,
  Upload,
  UserRound,
  X,
} from "lucide-react";

const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

function ImageUploadSlot({ title, subtitle, Icon, value, onChange, onClear }) {
  return (
    <label className={`upload-card ${value ? "has-image" : ""}`}>
      <input type="file" accept="image/*" onChange={onChange} />
      {value ? (
        <>
          <img className="preview" src={value.url} alt={title} />
          <span className="replace">
            <RefreshCw size={14} /> Replace
          </span>
          <button
            type="button"
            aria-label={`Remove ${title}`}
            className="remove"
            onClick={(event) => {
              event.preventDefault();
              event.stopPropagation();
              onClear();
            }}
          >
            <X size={13} />
          </button>
        </>
      ) : (
        <div className="empty">
          <span className="icon">
            <Icon size={19} />
          </span>
          <strong>{title}</strong>
          <small>{subtitle}</small>
          <span className="choose">
            <Upload size={14} /> Choose image
          </span>
        </div>
      )}
    </label>
  );
}

export default function App() {
  const [person, setPerson] = useState(null);
  const [garment, setGarment] = useState(null);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  const handleFileSelect = (setter) => (event) => {
    const file = event.target.files?.[0];
    if (!file) return;
    setter({ file, url: URL.createObjectURL(file) });
    setResult(null);
    setError("");
    event.target.value = "";
  };

  const runTryOn = async () => {
    setBusy(true);
    setError("");
    setResult(null);

    try {
      const formData = new FormData();
      formData.append("person_image", person.file);
      formData.append("garment_image", garment.file);

      const response = await fetch(`${API_URL}/api/try-on`, {
        method: "POST",
        body: formData,
      });
      const data = await response.json();

      if (!response.ok) {
        if (data.detail?.code === "pose_unavailable") {
          throw new Error(
            "The try-on service couldn't analyze this photo right now. Please try again later."
          );
        }
        throw new Error(
          data.detail?.message || data.detail || "Could not process these images."
        );
      }

      setResult(data);
    } catch (err) {
      setError(err.message || "Could not connect to the try-on service.");
    } finally {
      setBusy(false);
    }
  };

  const resetAll = () => {
    setPerson(null);
    setGarment(null);
    setResult(null);
    setError("");
  };

  return (
    <main>
      <header>
        <div className="brand">
          <div className="brand-mark">
            <Shirt size={19} />
          </div>
          <span>
            CORTEXIA <b>AI</b>
          </span>
        </div>
        <span className="badge">
          <i /> IMAGE TRY-ON
        </span>
      </header>

      <section className="intro">
        <div className="eyebrow">A NEW WAY TO GET DRESSED</div>
        <h1>
          See how it <em>fits.</em>
        </h1>
        <p>Bring a look to life. Add your photo and a top to create your try-on.</p>
      </section>

      <section className="workspace">
        <div className="inputs">
          <div className="step-title">
            <span>01</span>
            <div>
              <h2>Your images</h2>
              <p>Use a clear, front-facing photo for the best result.</p>
            </div>
          </div>

          <div className="upload-grid">
            <ImageUploadSlot
              title="Your photo"
              subtitle="Show your upper body clearly"
              Icon={UserRound}
              value={person}
              onChange={handleFileSelect(setPerson)}
              onClear={() => {
                setPerson(null);
                setResult(null);
              }}
            />
            <div className="plus">+</div>
            <ImageUploadSlot
              title="A top to try"
              subtitle="Shirt, tee, or other top"
              Icon={Shirt}
              value={garment}
              onChange={handleFileSelect(setGarment)}
              onClear={() => {
                setGarment(null);
                setResult(null);
              }}
            />
          </div>

          <div className="actions">
            <button
              className="primary"
              disabled={!person || !garment || busy}
              onClick={runTryOn}
            >
              {busy ? (
                <>
                  <LoaderCircle className="spin" size={17} /> Fitting your look…
                </>
              ) : (
                <>
                  Try it on <ArrowRight size={16} />
                </>
              )}
            </button>
            {(person || garment) && (
              <button className="text-button" onClick={resetAll} disabled={busy}>
                Start over
              </button>
            )}
          </div>

          {error && (
            <div className="error">
              <X size={16} />
              {error}
            </div>
          )}
        </div>

        <div className={`result ${result ? "ready" : ""}`}>
          <div className="step-title">
            <span>02</span>
            <div>
              <h2>Your try-on</h2>
              <p>
                {result
                  ? "Your look is ready to view."
                  : "Your result will appear here."}
              </p>
            </div>
          </div>

          <div className="result-canvas">
            {result ? (
              <>
                <img src={result.result} alt="Virtual try-on result" />
                <a
                  className="download"
                  href={result.result}
                  download="cortexia-try-on.png"
                >
                  <Download size={15} /> Download
                </a>
              </>
            ) : (
              <div className="result-empty">
                <div className="placeholder">
                  <UserRound size={35} />
                  <Shirt size={27} />
                </div>
                <span>
                  {busy
                    ? "Matching your look to your photo"
                    : "Your look, reimagined"}
                </span>
                {busy && (
                  <div className="progress">
                    <i />
                  </div>
                )}
              </div>
            )}
          </div>

          {result && (
            <div className="result-foot">
              <Check size={14} /> Try-on created <span>·</span>{" "}
              {((result.timings?.total_pipeline_ms || 0) / 1000).toFixed(1)} sec
            </div>
          )}
        </div>
      </section>

      <footer>
        <span>Built for everyday inspiration.</span>
        <span>One photo · One top · A fresh perspective</span>
      </footer>
    </main>
  );
}
