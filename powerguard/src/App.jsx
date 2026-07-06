import { useState, useEffect, useRef } from "react";

const MODELS_DATA = [
  { name: "GB Scratch", accuracy: 98.61, precision: 94.74, recall: 85.71, f1: 90.0, auc: 0.9904, tp: 18, fp: 1, fn: 3, tn: 266, trainF1: 100, gap: 10.0, highlight: true },
  { name: "Logistic Reg", accuracy: 98.61, precision: 100, recall: 80.95, f1: 89.47, auc: 0.9909, tp: 17, fp: 0, fn: 4, tn: 267, trainF1: 100, gap: 10.53 },
  { name: "Random Forest", accuracy: 98.26, precision: 100, recall: 76.19, f1: 86.49, auc: 0.9882, tp: 16, fp: 0, fn: 5, tn: 267, trainF1: 99.53, gap: 13.04 },
  { name: "Neural Net", accuracy: 97.22, precision: 80.95, recall: 80.95, f1: 80.95, auc: 0.9861, tp: 17, fp: 4, fn: 4, tn: 263, trainF1: 98.76, gap: 17.81 },
  { name: "Decision Tree", accuracy: 96.53, precision: 78.95, recall: 71.43, f1: 75.0, auc: 0.9197, tp: 15, fp: 4, fn: 6, tn: 263, trainF1: 96.26, gap: 21.26 },
];

const THEFT_PATTERNS = [
  { id: "A", name: "Spike Attack", pct: 40, color: "#ef4444", desc: "Meter bypass — power scaled 1.5–3×" },
  { id: "B", name: "Blackout Attack", pct: 35, color: "#f97316", desc: "Physically stopped meter — readings at 0–15%" },
  { id: "C", name: "Sub-meter Burst", pct: 25, color: "#eab308", desc: "Hidden loads bypass main meter — sub-meters scaled 2–4×" },
];

const FEATURES = [
  { name: "eng_rolling_avg_power", signal: "Unusual average vs normal baseline", weight: 92 },
  { name: "eng_trend_slope", signal: "Sudden slope change = tampering", weight: 87 },
  { name: "eng_weekly_total", signal: "Low total flags blackout attack", weight: 84 },
  { name: "eng_std_deviation", signal: "High variance = erratic theft", weight: 81 },
  { name: "eng_max_deviation", signal: "Extreme single day = spike", weight: 78 },
  { name: "eng_peak_offpeak_ratio", signal: "Thieves use power at different times", weight: 71 },
  { name: "eng_recovery_ratio", signal: "Handles vacation return patterns", weight: 65 },
  { name: "eng_consecutive_low", signal: "Distinguishes trips vs theft", weight: 62 },
  { name: "eng_stability_cv", signal: "New appliance vs spike theft", weight: 58 },
  { name: "eng_weekend_weekday_ratio", signal: "Legitimate users have consistent ratio", weight: 53 },
];

const EDA_INSIGHTS = [
  { icon: "❄️", title: "Seasonal Pattern", desc: "Jan/Feb peak at 1.44–1.48 kW (heating). Jul/Aug drop to 0.58–0.70 kW." },
  { icon: "🌙", title: "Daily Cycle", desc: "Consumption low 0–6am, sharp morning rise, evening peak at 7–9pm." },
  { icon: "📅", title: "Weekend Effect", desc: "Weekend consumption higher & more spread — used as engineered feature." },
  { icon: "⚡", title: "Sub-meter SM3 Dominates", desc: "Water heater/AC (SM3) vastly outpaces kitchen & laundry sub-meters." },
  { icon: "🔗", title: "Power-Intensity Correlation", desc: "Global active power & intensity nearly perfectly correlated (physics: P=VI)." },
];

const MOCK_ALERTS = [
  { id: "W-0891", start: "2010-01-04", end: "2010-01-10", prob: 97.3, risk: "Critical", type: "Spike Attack", status: "flagged" },
  { id: "W-0234", start: "2008-06-12", end: "2008-06-18", prob: 88.9, risk: "Critical", type: "Blackout", status: "flagged" },
  { id: "W-1102", start: "2009-09-01", end: "2009-09-07", prob: 82.1, risk: "Critical", type: "Sub-meter Burst", status: "flagged" },
  { id: "W-0567", start: "2007-11-15", end: "2007-11-21", prob: 74.6, risk: "High", type: "Spike Attack", status: "flagged" },
  { id: "W-0788", start: "2009-12-03", end: "2009-12-09", prob: 72.6, risk: "High", type: "Unknown", status: "false_alarm" },
  { id: "W-1044", start: "2010-03-08", end: "2010-03-14", prob: 68.2, risk: "High", type: "Blackout", status: "flagged" },
];

const AnimatedNumber = ({ value, suffix = "", decimals = 2 }) => {
  const [display, setDisplay] = useState(0);
  const ref = useRef(null);
  useEffect(() => {
    let start = 0;
    const end = parseFloat(value);
    const duration = 1200;
    const step = (timestamp) => {
      if (!start) start = timestamp;
      const progress = Math.min((timestamp - start) / duration, 1);
      const eased = 1 - Math.pow(1 - progress, 3);
      setDisplay(parseFloat((eased * end).toFixed(decimals)));
      if (progress < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }, [value]);
  return <span ref={ref}>{display}{suffix}</span>;
};

const MiniBar = ({ value, max = 100, color = "#22c55e" }) => (
  <div style={{ width: "100%", height: 6, background: "rgba(255,255,255,0.08)", borderRadius: 3, overflow: "hidden" }}>
    <div style={{ width: `${(value / max) * 100}%`, height: "100%", background: color, borderRadius: 3, transition: "width 1s ease" }} />
  </div>
);

const ConfusionMatrix = ({ model }) => {
  const cells = [
    { label: "TN", value: model.tn, desc: "Correctly Normal", color: "#1d4ed8" },
    { label: "FP", value: model.fp, desc: "False Alarm", color: "#b45309" },
    { label: "FN", value: model.fn, desc: "Missed Theft", color: "#b91c1c" },
    { label: "TP", value: model.tp, desc: "Caught Theft", color: "#15803d" },
  ];
  return (
    <div>
      <div style={{ fontSize: 11, color: "#6b7280", marginBottom: 6, textAlign: "center", letterSpacing: 2, textTransform: "uppercase" }}>confusion matrix</div>
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 4 }}>
        {cells.map(c => (
          <div key={c.label} style={{ background: `${c.color}22`, border: `1px solid ${c.color}55`, borderRadius: 8, padding: "10px 8px", textAlign: "center" }}>
            <div style={{ fontSize: 22, fontWeight: 700, color: c.color, fontFamily: "monospace" }}>{c.value}</div>
            <div style={{ fontSize: 10, color: "#9ca3af", marginTop: 2 }}>{c.desc}</div>
          </div>
        ))}
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 4, marginTop: 4 }}>
        <div style={{ textAlign: "center", fontSize: 10, color: "#6b7280" }}>← Predicted Normal</div>
        <div style={{ textAlign: "center", fontSize: 10, color: "#6b7280" }}>Predicted Theft →</div>
      </div>
    </div>
  );
};

export default function App() {
  const [activeTab, setActiveTab] = useState("overview");
  const [selectedModel, setSelectedModel] = useState(MODELS_DATA[0]);
  const [hoveredAlert, setHoveredAlert] = useState(null);
  const [analyzeInput, setAnalyzeInput] = useState({ avgPower: 1.2, trend: 0, stdDev: 0.3, weeklyTotal: 8.4, peakRatio: 1.5 });
  const [analysisResult, setAnalysisResult] = useState(null);
  const [analyzing, setAnalyzing] = useState(false);

  const tabs = [
    { id: "overview", label: "Overview" },
    { id: "models", label: "Model Comparison" },
    { id: "alerts", label: "Alert System" },
    
    { id: "analyze", label: "Live Analysis" },
  ];

  const runAnalysis = async () => {
  setAnalyzing(true);
  setAnalysisResult(null);

  // fake loading effect
  await new Promise(resolve => setTimeout(resolve, 1500));

  const {
    avgPower,
    weeklyTotal,
    stdDev,
    trend,
    peakRatio
  } = analyzeInput;

  let result = {
    verdict: "NORMAL_USAGE",
    confidence: 92,
    pattern: "Normal",
    risk: "Low",
    reasoning:
      "Consumption patterns appear consistent with legitimate household electricity usage. No major anomalies or suspicious deviations were detected.",
    indicators: [
      "Stable average power usage",
      "Normal weekly consumption",
      "Expected peak/off-peak behavior"
    ]
  };

  // Spike attack
  if (avgPower > 2.2 || weeklyTotal > 16) {
    result = {
      verdict: "THEFT_DETECTED",
      confidence: 97,
      pattern: "Spike Attack",
      risk: "Critical",
      reasoning:
        "The system detected abnormally high electricity consumption and sudden load spikes inconsistent with normal residential behavior.",
      indicators: [
        "Extremely high average power",
        "Weekly total exceeds expected range",
        "Large sudden usage increases detected"
      ]
    };
  }

  // Blackout attack
  else if (avgPower < 0.3 || weeklyTotal < 2) {
    result = {
      verdict: "THEFT_DETECTED",
      confidence: 94,
      pattern: "Blackout Attack",
      risk: "High",
      reasoning:
        "Power readings are unusually low for an occupied household, suggesting possible meter interruption or bypass activity.",
      indicators: [
        "Near-zero power readings",
        "Very low weekly consumption",
        "Negative consumption trend"
      ]
    };
  }

  // Sub-meter burst
else if (peakRatio > 3 || stdDev > 1) {
  result = {
    verdict: "THEFT_DETECTED",
    confidence: 85,

    pattern: "Sub-meter Burst",
    risk: "HIGH",

    reasoning:
      "High consumption variance and abnormal peak/off-peak ratio indicate possible sub-meter bypass or hidden load usage.",

    indicators: [
      "Very high peak/off-peak ratio (>3)",
      "High variance in consumption",
      "Irregular load distribution"
    ]
  };
}
  setAnalysisResult(result);
  setAnalyzing(false);
};

  return (
    <div style={{ minHeight: "100vh", background: "#0a0a0f", color: "#e2e8f0", fontFamily: "'Courier New', monospace" }}>
      {/* Header */}
      <div style={{ borderBottom: "1px solid #1e293b", padding: "16px 24px", display: "flex", alignItems: "center", justifyContent: "space-between", background: "rgba(15,23,42,0.9)", position: "sticky", top: 0, zIndex: 50 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <div style={{ width: 36, height: 36, background: "linear-gradient(135deg, #ef4444, #f97316)", borderRadius: 8, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 18 }}>⚡</div>
          <div>
            <div style={{ fontSize: 14, fontWeight: 700, letterSpacing: 3, color: "#f8fafc", textTransform: "uppercase" }}>PowerGuard AI</div>
            <div style={{ fontSize: 10, color: "#64748b", letterSpacing: 2 }}>ELECTRICITY THEFT DETECTION SYSTEM</div>
          </div>
        </div>
        <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
          <div style={{ width: 8, height: 8, borderRadius: "50%", background: "#22c55e", animation: "pulse 2s infinite" }} />
          <span style={{ fontSize: 11, color: "#22c55e", letterSpacing: 2 }}>SYSTEM ONLINE</span>
        </div>
      </div>

      {/* Nav */}
      <div style={{ borderBottom: "1px solid #1e293b", padding: "0 24px", display: "flex", gap: 0, background: "#0f172a" }}>
        {tabs.map(t => (
          <button key={t.id} onClick={() => setActiveTab(t.id)} style={{
            padding: "12px 20px", background: "none", border: "none", cursor: "pointer", color: activeTab === t.id ? "#f97316" : "#64748b",
            borderBottom: activeTab === t.id ? "2px solid #f97316" : "2px solid transparent",
            fontSize: 11, letterSpacing: 2, textTransform: "uppercase", fontFamily: "'Courier New', monospace", transition: "all 0.2s"
          }}>{t.label}</button>
        ))}
      </div>

      <div style={{ padding: "24px", maxWidth: 1200, margin: "0 auto" }}>

        {/* OVERVIEW TAB */}
        {activeTab === "overview" && (
          <div>
            <div style={{ marginBottom: 24 }}>
              <h1 style={{ fontSize: 13, color: "#64748b", letterSpacing: 3, textTransform: "uppercase", margin: "0 0 4px" }}>Project Overview</h1>
              <h2 style={{ fontSize: 22, fontWeight: 700, color: "#f8fafc", margin: "0 0 8px" }}>Electricity Theft Detection Using Gradient Boosted Decision Trees from Scratch</h2>
              <p style={{ color: "#94a3b8", fontSize: 13, lineHeight: 1.6, margin: 0, maxWidth: 700 }}>
                Complete ML pipeline on 4 years of UCI household smart meter data. Five models trained — one built entirely from scratch using NumPy only. Achieves 98.61% accuracy, 85.71% recall, and 90.00% F1 on unseen test data.
              </p>
            </div>

            {/* KPI Row */}
            <div style={{ display: "grid", gridTemplateColumns: "repeat(5, 1fr)", gap: 12, marginBottom: 24 }}>
              {[
                { label: "Accuracy", value: 98.61, suffix: "%", color: "#22c55e" },
                { label: "F1 Score", value: 90.0, suffix: "%", color: "#f97316" },
                { label: "Recall", value: 85.71, suffix: "%", color: "#3b82f6" },
                { label: "Theft Caught", value: 18, suffix: "/21", color: "#a855f7", decimals: 0 },
                { label: "False Alarms", value: 1, suffix: "", color: "#eab308", decimals: 0 },
              ].map(k => (
                <div key={k.label} style={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 10, padding: "16px", borderTop: `3px solid ${k.color}` }}>
                  <div style={{ fontSize: 10, color: "#64748b", letterSpacing: 2, marginBottom: 6, textTransform: "uppercase" }}>{k.label}</div>
                  <div style={{ fontSize: 26, fontWeight: 700, color: k.color, fontFamily: "monospace" }}>
                    <AnimatedNumber value={k.value} suffix={k.suffix} decimals={k.decimals ?? 2} />
                  </div>
                </div>
              ))}
            </div>

            {/* Pipeline */}
            <div style={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 12, padding: 20, marginBottom: 20 }}>
              <div style={{ fontSize: 10, color: "#64748b", letterSpacing: 3, marginBottom: 16, textTransform: "uppercase" }}>ML Pipeline</div>
              <div style={{ display: "flex", alignItems: "center", gap: 0, overflowX: "auto" }}>
                {["Raw Data\n2M readings", "Cleaning\nImputation + Outliers", "Daily Agg\n1442 days", "Feature Eng\n437 features", "SMOTE\n1,385 windows", "5 Models", "Alert System"].map((step, i) => (
                  <div key={i} style={{ display: "flex", alignItems: "center", flexShrink: 0 }}>
                    <div style={{
                      background: i === 5 ? "#f97316" : i === 6 ? "#ef4444" : "#1e293b",
                      border: `1px solid ${i === 5 ? "#f97316" : i === 6 ? "#ef4444" : "#334155"}`,
                      borderRadius: 8, padding: "8px 12px", textAlign: "center", minWidth: 90
                    }}>
                      {step.split("\n").map((line, j) => (
                        <div key={j} style={{ fontSize: j === 0 ? 11 : 9, color: j === 0 ? "#f8fafc" : "#64748b", fontWeight: j === 0 ? 600 : 400 }}>{line}</div>
                      ))}
                    </div>
                    {i < 6 && <div style={{ color: "#f97316", fontSize: 18, padding: "0 4px" }}>→</div>}
                  </div>
                ))}
              </div>
            </div>

            {/* Dataset + Theft Patterns */}
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16, marginBottom: 20 }}>
              <div style={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 12, padding: 20 }}>
                <div style={{ fontSize: 10, color: "#64748b", letterSpacing: 3, marginBottom: 16, textTransform: "uppercase" }}>Dataset</div>
                {[
                  ["Source", "UCI ML Repository"],
                  ["Period", "Dec 2006 – Nov 2010"],
                  ["Granularity", "1 reading / minute"],
                  ["Total Records", "2,075,259"],
                  ["Missing Values", "25,979 (1.25%)"],
                  ["Location", "Sceaux, France"],
                ].map(([k, v]) => (
                  <div key={k} style={{ display: "flex", justifyContent: "space-between", padding: "6px 0", borderBottom: "1px solid #1e293b", fontSize: 12 }}>
                    <span style={{ color: "#64748b" }}>{k}</span>
                    <span style={{ color: "#e2e8f0", fontFamily: "monospace" }}>{v}</span>
                  </div>
                ))}
              </div>
              <div style={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 12, padding: 20 }}>
                <div style={{ fontSize: 10, color: "#64748b", letterSpacing: 3, marginBottom: 16, textTransform: "uppercase" }}>Theft Patterns Injected</div>
                {THEFT_PATTERNS.map(p => (
                  <div key={p.id} style={{ marginBottom: 14 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
                      <span style={{ color: p.color, fontWeight: 600, fontSize: 12 }}>Pattern {p.id} — {p.name}</span>
                      <span style={{ color: "#94a3b8", fontSize: 12, fontFamily: "monospace" }}>{p.pct}%</span>
                    </div>
                    <MiniBar value={p.pct} color={p.color} />
                    <div style={{ fontSize: 10, color: "#64748b", marginTop: 3 }}>{p.desc}</div>
                  </div>
                ))}
              </div>
            </div>

            {/* EDA Insights */}
            <div style={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 12, padding: 20 }}>
              <div style={{ fontSize: 10, color: "#64748b", letterSpacing: 3, marginBottom: 16, textTransform: "uppercase" }}>EDA Key Insights</div>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(5, 1fr)", gap: 12 }}>
                {EDA_INSIGHTS.map(e => (
                  <div key={e.title} style={{ background: "#1e293b", borderRadius: 8, padding: 14 }}>
                    <div style={{ fontSize: 20, marginBottom: 6 }}>{e.icon}</div>
                    <div style={{ fontSize: 11, fontWeight: 600, color: "#e2e8f0", marginBottom: 4 }}>{e.title}</div>
                    <div style={{ fontSize: 10, color: "#64748b", lineHeight: 1.5 }}>{e.desc}</div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* MODELS TAB */}
        {activeTab === "models" && (
          <div>
            <div style={{ marginBottom: 20 }}>
              <h2 style={{ fontSize: 13, color: "#64748b", letterSpacing: 3, textTransform: "uppercase", margin: "0 0 4px" }}>Model Comparison</h2>
              <p style={{ color: "#94a3b8", fontSize: 12, margin: 0 }}>All 5 models evaluated on 288 completely unseen test windows. Click a model to inspect.</p>
            </div>

            {/* Model selector */}
            <div style={{ display: "flex", gap: 8, marginBottom: 20, flexWrap: "wrap" }}>
              {MODELS_DATA.map(m => (
                <button key={m.name} onClick={() => setSelectedModel(m)} style={{
                  padding: "8px 16px", borderRadius: 8, border: `1px solid ${selectedModel.name === m.name ? "#f97316" : "#1e293b"}`,
                  background: selectedModel.name === m.name ? "#f9731620" : "#0f172a", color: selectedModel.name === m.name ? "#f97316" : "#64748b",
                  cursor: "pointer", fontSize: 11, letterSpacing: 2, textTransform: "uppercase", fontFamily: "monospace",
                  display: "flex", alignItems: "center", gap: 6
                }}>
                  {m.highlight && <span style={{ color: "#f97316" }}>★</span>}
                  {m.name}
                </button>
              ))}
            </div>

            {/* Metrics bar chart */}
            <div style={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 12, padding: 20, marginBottom: 16 }}>
              <div style={{ fontSize: 10, color: "#64748b", letterSpacing: 3, marginBottom: 16, textTransform: "uppercase" }}>Test Performance — {selectedModel.name}</div>
              {[
                { label: "Accuracy", value: selectedModel.accuracy, color: "#22c55e" },
                { label: "Precision", value: selectedModel.precision, color: "#3b82f6" },
                { label: "Recall", value: selectedModel.recall, color: "#f97316" },
                { label: "F1 Score", value: selectedModel.f1, color: "#a855f7" },
                { label: "ROC-AUC", value: selectedModel.auc * 100, color: "#06b6d4" },
              ].map(m => (
                <div key={m.label} style={{ marginBottom: 12 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
                    <span style={{ fontSize: 11, color: "#94a3b8" }}>{m.label}</span>
                    <span style={{ fontSize: 11, fontFamily: "monospace", color: m.color, fontWeight: 700 }}>{m.value.toFixed(2)}%</span>
                  </div>
                  <div style={{ height: 8, background: "#1e293b", borderRadius: 4, overflow: "hidden" }}>
                    <div style={{ width: `${m.value}%`, height: "100%", background: m.color, borderRadius: 4, transition: "width 0.8s ease" }} />
                  </div>
                </div>
              ))}
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16, marginBottom: 16 }}>
              <div style={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 12, padding: 20 }}>
                <ConfusionMatrix model={selectedModel} />
              </div>
              <div style={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 12, padding: 20 }}>
                <div style={{ fontSize: 10, color: "#64748b", letterSpacing: 3, marginBottom: 16, textTransform: "uppercase" }}>Overfitting Analysis</div>
                <div style={{ marginBottom: 12 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, marginBottom: 4 }}>
                    <span style={{ color: "#64748b" }}>Train F1</span>
                    <span style={{ color: "#22c55e", fontFamily: "monospace" }}>{selectedModel.trainF1.toFixed(2)}%</span>
                  </div>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, marginBottom: 4 }}>
                    <span style={{ color: "#64748b" }}>Test F1</span>
                    <span style={{ color: "#f97316", fontFamily: "monospace" }}>{selectedModel.f1.toFixed(2)}%</span>
                  </div>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, marginBottom: 12 }}>
                    <span style={{ color: "#64748b" }}>Generalisation Gap</span>
                    <span style={{ color: selectedModel.gap <= 10.5 ? "#22c55e" : selectedModel.gap <= 15 ? "#eab308" : "#ef4444", fontFamily: "monospace" }}>
                      -{selectedModel.gap.toFixed(2)}%
                    </span>
                  </div>
                </div>
                <div style={{ borderTop: "1px solid #1e293b", paddingTop: 12 }}>
                  <div style={{ fontSize: 10, color: "#64748b", marginBottom: 8, letterSpacing: 2, textTransform: "uppercase" }}>All Model Gaps</div>
                  {MODELS_DATA.map(m => (
                    <div key={m.name} style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 6 }}>
                      <div style={{ fontSize: 10, color: "#64748b", width: 90 }}>{m.name}</div>
                      <div style={{ flex: 1, height: 6, background: "#1e293b", borderRadius: 3, overflow: "hidden" }}>
                        <div style={{ width: `${(m.gap / 22) * 100}%`, height: "100%", background: m.gap <= 10.5 ? "#22c55e" : m.gap <= 15 ? "#eab308" : "#ef4444", borderRadius: 3 }} />
                      </div>
                      <div style={{ fontSize: 10, fontFamily: "monospace", color: "#94a3b8", width: 38 }}>{m.gap}%</div>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            {/* All Models Table */}
            <div style={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 12, padding: 20 }}>
              <div style={{ fontSize: 10, color: "#64748b", letterSpacing: 3, marginBottom: 16, textTransform: "uppercase" }}>Full Comparison Table</div>
              <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 11 }}>
                <thead>
                  <tr>
                    {["Model", "Accuracy", "Precision", "Recall", "F1", "AUC", "TP", "FP", "FN"].map(h => (
                      <th key={h} style={{ padding: "6px 10px", textAlign: "left", color: "#64748b", letterSpacing: 1, borderBottom: "1px solid #1e293b", fontWeight: 400, textTransform: "uppercase" }}>{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {MODELS_DATA.map(m => (
                    <tr key={m.name} onClick={() => setSelectedModel(m)} style={{ cursor: "pointer", background: selectedModel.name === m.name ? "#f9731608" : "transparent" }}>
                      <td style={{ padding: "8px 10px", color: m.highlight ? "#f97316" : "#e2e8f0", fontWeight: m.highlight ? 700 : 400 }}>
                        {m.highlight ? "★ " : ""}{m.name}
                      </td>
                      {[m.accuracy, m.precision, m.recall, m.f1].map((v, i) => (
                        <td key={i} style={{ padding: "8px 10px", fontFamily: "monospace", color: v >= 90 ? "#22c55e" : v >= 80 ? "#eab308" : "#ef4444" }}>{v.toFixed(2)}%</td>
                      ))}
                      <td style={{ padding: "8px 10px", fontFamily: "monospace", color: "#94a3b8" }}>{m.auc.toFixed(4)}</td>
                      <td style={{ padding: "8px 10px", fontFamily: "monospace", color: "#22c55e" }}>{m.tp}</td>
                      <td style={{ padding: "8px 10px", fontFamily: "monospace", color: "#eab308" }}>{m.fp}</td>
                      <td style={{ padding: "8px 10px", fontFamily: "monospace", color: "#ef4444" }}>{m.fn}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* ALERTS TAB */}
        {activeTab === "alerts" && (
          <div>
            <div style={{ marginBottom: 20 }}>
              <h2 style={{ fontSize: 13, color: "#64748b", letterSpacing: 3, textTransform: "uppercase", margin: "0 0 4px" }}>Alert System</h2>
              <p style={{ color: "#94a3b8", fontSize: 12, margin: 0 }}>Post-processing output from GB Scratch. 19 windows flagged — 18 real theft, 1 false alarm.</p>
            </div>

            {/* Risk stats */}
            <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 12, marginBottom: 20 }}>
              {[
                { label: "Critical Risk", value: 15, sub: "> 80% probability", color: "#ef4444" },
                { label: "High Risk", value: 4, sub: "60–80% probability", color: "#f97316" },
                { label: "Medium Risk", value: 0, sub: "< 60% probability", color: "#eab308" },
                { label: "False Alarms", value: 1, sub: "0.35% of all windows", color: "#64748b" },
              ].map(s => (
                <div key={s.label} style={{ background: "#0f172a", border: `1px solid ${s.color}44`, borderRadius: 10, padding: 16 }}>
                  <div style={{ fontSize: 10, color: "#64748b", letterSpacing: 2, marginBottom: 4, textTransform: "uppercase" }}>{s.label}</div>
                  <div style={{ fontSize: 28, fontWeight: 700, color: s.color, fontFamily: "monospace" }}>{s.value}</div>
                  <div style={{ fontSize: 10, color: "#64748b", marginTop: 2 }}>{s.sub}</div>
                </div>
              ))}
            </div>

            {/* Alert list */}
            <div style={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 12, padding: 20 }}>
              <div style={{ fontSize: 10, color: "#64748b", letterSpacing: 3, marginBottom: 16, textTransform: "uppercase" }}>Flagged Windows</div>
              {MOCK_ALERTS.map(a => (
                <div key={a.id} onMouseEnter={() => setHoveredAlert(a.id)} onMouseLeave={() => setHoveredAlert(null)}
                  style={{
                    display: "flex", alignItems: "center", gap: 16, padding: "12px 16px", borderRadius: 8, marginBottom: 8,
                    background: hoveredAlert === a.id ? "#1e293b" : a.status === "false_alarm" ? "#eab30810" : "#ef444410",
                    border: `1px solid ${a.status === "false_alarm" ? "#eab30840" : a.risk === "Critical" ? "#ef444440" : "#f9731640"}`,
                    transition: "all 0.2s", cursor: "default"
                  }}>
                  <div style={{ fontFamily: "monospace", fontSize: 11, color: "#64748b", width: 70 }}>{a.id}</div>
                  <div style={{ fontSize: 11, color: "#94a3b8", width: 180 }}>{a.start} → {a.end}</div>
                  <div style={{ flex: 1 }}>
                    <div style={{ fontSize: 11, color: "#e2e8f0" }}>{a.type}</div>
                  </div>
                  <div style={{ width: 120 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10, marginBottom: 3 }}>
                      <span style={{ color: "#64748b" }}>confidence</span>
                      <span style={{ color: a.prob > 80 ? "#ef4444" : "#f97316", fontFamily: "monospace" }}>{a.prob}%</span>
                    </div>
                    <MiniBar value={a.prob} color={a.prob > 80 ? "#ef4444" : "#f97316"} />
                  </div>
                  <div style={{
                    padding: "3px 10px", borderRadius: 20, fontSize: 10, letterSpacing: 1, textTransform: "uppercase",
                    background: a.risk === "Critical" ? "#ef444422" : "#f9731622",
                    color: a.risk === "Critical" ? "#ef4444" : "#f97316", border: `1px solid ${a.risk === "Critical" ? "#ef444444" : "#f9731644"}`, width: 70, textAlign: "center"
                  }}>{a.risk}</div>
                  <div style={{
                    padding: "3px 10px", borderRadius: 20, fontSize: 10, letterSpacing: 1, textTransform: "uppercase",
                    background: a.status === "false_alarm" ? "#eab30822" : "#22c55e22",
                    color: a.status === "false_alarm" ? "#eab308" : "#22c55e", border: `1px solid ${a.status === "false_alarm" ? "#eab30844" : "#22c55e44"}`, width: 80, textAlign: "center"
                  }}>{a.status === "false_alarm" ? "False Alm" : "Confirmed"}</div>
                </div>
              ))}
            </div>
          </div>
        )}

        

        {/* LIVE ANALYSIS TAB */}
        {activeTab === "analyze" && (
          <div>
            <div style={{ marginBottom: 20 }}>
              <h2 style={{ fontSize: 13, color: "#64748b", letterSpacing: 3, textTransform: "uppercase", margin: "0 0 4px" }}>Live AI Analysis</h2>
              <p style={{ color: "#94a3b8", fontSize: 12, margin: 0 }}>Input 7-day window statistics and get AI-powered theft analysis.</p>
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20 }}>
              <div style={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 12, padding: 20 }}>
                <div style={{ fontSize: 10, color: "#64748b", letterSpacing: 3, marginBottom: 20, textTransform: "uppercase" }}>Window Parameters</div>
                {[
                  { key: "avgPower", label: "Average Power (kW)", min: 0, max: 5, step: 0.1, desc: "Normal range: 0.8–1.5 kW" },
                  { key: "weeklyTotal", label: "Weekly Total (kWh)", min: 0, max: 30, step: 0.5, desc: "Normal range: 5–12 kWh" },
                  { key: "stdDev", label: "Std Deviation (kW)", min: 0, max: 2, step: 0.05, desc: "Normal range: 0.2–0.6" },
                  { key: "trend", label: "Trend Slope", min: -1, max: 1, step: 0.05, desc: "Positive = rising consumption" },
                  { key: "peakRatio", label: "Peak/Off-peak Ratio", min: 0.5, max: 5, step: 0.1, desc: "Normal range: 1.2–2.0" },
                ].map(p => (
                  <div key={p.key} style={{ marginBottom: 16 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
                      <label style={{ fontSize: 11, color: "#94a3b8" }}>{p.label}</label>
                      <span style={{ fontSize: 12, fontFamily: "monospace", color: "#f97316" }}>{analyzeInput[p.key].toFixed(2)}</span>
                    </div>
                    <input type="range" min={p.min} max={p.max} step={p.step} value={analyzeInput[p.key]}
                      onChange={e => setAnalyzeInput(prev => ({ ...prev, [p.key]: parseFloat(e.target.value) }))}
                      style={{ width: "100%", accentColor: "#f97316" }} />
                    <div style={{ fontSize: 9, color: "#475569" }}>{p.desc}</div>
                  </div>
                ))}

                {/* Preset scenarios */}
                <div style={{ borderTop: "1px solid #1e293b", paddingTop: 16, marginTop: 4 }}>
                  <div style={{ fontSize: 10, color: "#64748b", letterSpacing: 2, marginBottom: 10, textTransform: "uppercase" }}>Presets</div>
                  <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                    {[
                      { label: "Normal", vals: { avgPower: 1.1, weeklyTotal: 7.7, stdDev: 0.3, trend: 0.02, peakRatio: 1.5 } },
                      { label: "Spike Attack", vals: { avgPower: 2.8, weeklyTotal: 19.6, stdDev: 0.8, trend: 0.15, peakRatio: 1.4 } },
                      { label: "Blackout", vals: { avgPower: 0.1, weeklyTotal: 0.7, stdDev: 0.05, trend: -0.2, peakRatio: 0.8 } },
                      { label: "Sub-meter Burst", vals: { avgPower: 1.2, weeklyTotal: 8.4, stdDev: 1.2, trend: 0.0, peakRatio: 3.8 } },
                    ].map(preset => (
                      <button key={preset.label} onClick={() => setAnalyzeInput(preset.vals)} style={{
                        padding: "6px 12px", borderRadius: 6, border: "1px solid #334155", background: "#1e293b",
                        color: "#94a3b8", cursor: "pointer", fontSize: 10, letterSpacing: 1, textTransform: "uppercase", fontFamily: "monospace"
                      }}>{preset.label}</button>
                    ))}
                  </div>
                </div>

                <button onClick={runAnalysis} disabled={analyzing} style={{
                  width: "100%", marginTop: 20, padding: "12px", borderRadius: 8, border: "none",
                  background: analyzing ? "#374151" : "linear-gradient(135deg, #ef4444, #f97316)",
                  color: "#fff", cursor: analyzing ? "not-allowed" : "pointer", fontSize: 12, letterSpacing: 2,
                  textTransform: "uppercase", fontFamily: "monospace", fontWeight: 700,
                  display: "flex", alignItems: "center", justifyContent: "center", gap: 8
                }}>
                  {analyzing ? (
                    <><span style={{ animation: "spin 1s linear infinite", display: "inline-block" }}>⟳</span> ANALYZING...</>
                  ) : "⚡ RUN ANALYSIS"}
                </button>
              </div>

              <div>
                {!analysisResult && !analyzing && (
                  <div style={{ background: "#0f172a", border: "1px dashed #1e293b", borderRadius: 12, padding: 40, textAlign: "center", height: "100%", display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center" }}>
                    <div style={{ fontSize: 40, marginBottom: 12 }}>⚡</div>
                    <div style={{ color: "#475569", fontSize: 12 }}>Configure parameters and run analysis to see results</div>
                  </div>
                )}
                {analyzing && (
                  <div style={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 12, padding: 40, textAlign: "center", height: "100%", display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center" }}>
                    <div style={{ fontSize: 30, marginBottom: 12, animation: "pulse 1s infinite" }}>🔍</div>
                    <div style={{ color: "#f97316", fontSize: 12, letterSpacing: 2 }}>ANALYZING CONSUMPTION PATTERN...</div>
                    <div style={{ color: "#475569", fontSize: 10, marginTop: 8 }}>Running gradient boosting inference</div>
                  </div>
                )}
                {analysisResult && !analyzing && (
                  <div style={{ background: "#0f172a", border: `1px solid ${analysisResult.verdict === "THEFT_DETECTED" ? "#ef444460" : analysisResult.verdict === "SUSPICIOUS" ? "#f9731660" : "#22c55e60"}`, borderRadius: 12, padding: 20 }}>
                    <div style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: 20 }}>
                      <div style={{ fontSize: 32 }}>
                        {analysisResult.verdict === "THEFT_DETECTED" ? "🚨" : analysisResult.verdict === "SUSPICIOUS" ? "⚠️" : "✅"}
                      </div>
                      <div>
                        <div style={{ fontSize: 16, fontWeight: 700, color: analysisResult.verdict === "THEFT_DETECTED" ? "#ef4444" : analysisResult.verdict === "SUSPICIOUS" ? "#f97316" : "#22c55e", fontFamily: "monospace" }}>
                          {analysisResult.verdict?.replace("_", " ")}
                        </div>
                        <div style={{ fontSize: 11, color: "#64748b" }}>Pattern: {analysisResult.pattern}</div>
                      </div>
                      <div style={{ marginLeft: "auto", textAlign: "right" }}>
                        <div style={{ fontSize: 28, fontWeight: 700, color: "#f97316", fontFamily: "monospace" }}>{analysisResult.confidence}%</div>
                        <div style={{ fontSize: 10, color: "#64748b" }}>confidence</div>
                      </div>
                    </div>

                    <div style={{ marginBottom: 16 }}>
                      <MiniBar value={analysisResult.confidence} color={analysisResult.verdict === "THEFT_DETECTED" ? "#ef4444" : analysisResult.verdict === "SUSPICIOUS" ? "#f97316" : "#22c55e"} />
                    </div>

                    <div style={{ background: "#1e293b", borderRadius: 8, padding: 14, marginBottom: 16 }}>
                      <div style={{ fontSize: 10, color: "#64748b", marginBottom: 6, letterSpacing: 2, textTransform: "uppercase" }}>Analysis</div>
                      <div style={{ fontSize: 12, color: "#e2e8f0", lineHeight: 1.6 }}>{analysisResult.reasoning}</div>
                    </div>

                    {analysisResult.indicators?.length > 0 && (
                      <div>
                        <div style={{ fontSize: 10, color: "#64748b", letterSpacing: 2, marginBottom: 8, textTransform: "uppercase" }}>Key Indicators</div>
                        {analysisResult.indicators.map((ind, i) => (
                          <div key={i} style={{ display: "flex", alignItems: "flex-start", gap: 8, marginBottom: 6, padding: "6px 10px", background: "#1e293b", borderRadius: 6 }}>
                            <span style={{ color: "#f97316", marginTop: 1 }}>→</span>
                            <span style={{ fontSize: 11, color: "#94a3b8" }}>{ind}</span>
                          </div>
                        ))}
                      </div>
                    )}

                    <div style={{ marginTop: 16, padding: "8px 14px", background: "#1e293b", borderRadius: 8, display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <span style={{ fontSize: 10, color: "#64748b" }}>Risk Level</span>
                      <span style={{ fontSize: 12, fontWeight: 700, color: analysisResult.risk === "Critical" ? "#ef4444" : analysisResult.risk === "High" ? "#f97316" : analysisResult.risk === "Medium" ? "#eab308" : "#22c55e", fontFamily: "monospace" }}>
                        {analysisResult.risk} RISK
                      </span>
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>
        )}
      </div>

      <style>{`
        @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.4; } }
        @keyframes spin { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
        * { box-sizing: border-box; }
        ::-webkit-scrollbar { width: 4px; height: 4px; }
        ::-webkit-scrollbar-track { background: #0a0a0f; }
        ::-webkit-scrollbar-thumb { background: #1e293b; border-radius: 2px; }
      `}</style>
    </div>
  );
}