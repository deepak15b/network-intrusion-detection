import React, { useState, useEffect } from 'react';
import { 
  ShieldAlert, 
  ShieldCheck, 
  Activity, 
  Cpu, 
  Server, 
  Database, 
  Upload, 
  RefreshCw, 
  Layers, 
  BarChart3, 
  AlertTriangle,
  CheckCircle2,
  FileSpreadsheet
} from 'lucide-react';

export default function App() {
  const [activeTab, setActiveTab] = useState('inspector');
  const [presets, setPresets] = useState([]);
  const [modelInfo, setModelInfo] = useState(null);
  const [selectedPresetId, setSelectedPresetId] = useState('');
  
  // Form fields for live packet inspector
  const [formData, setFormData] = useState({
    protocol_type: 'tcp',
    service: 'ftp_data',
    flag: 'SF',
    duration: 2,
    src_bytes: 12983,
    dst_bytes: 0,
    count: 1,
    srv_count: 1,
    same_srv_rate: 1.0,
    diff_srv_rate: 0.0,
    dst_host_count: 134,
    dst_host_srv_count: 86,
    dst_host_same_srv_rate: 0.61,
    dst_host_diff_srv_rate: 0.04,
    dst_host_same_src_port_rate: 0.61,
    dst_host_srv_diff_host_rate: 0.02,
    dst_host_rerror_rate: 0.0,
    dst_host_srv_rerror_rate: 0.0
  });

  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  // Batch analysis states
  const [batchLoading, setBatchLoading] = useState(false);
  const [batchResults, setBatchResults] = useState(null);
  const [batchError, setBatchError] = useState(null);

  // Fetch presets and model info on initial load
  useEffect(() => {
    fetch('/api/sample-inputs')
      .then(res => res.json())
      .then(data => {
        if (data.presets && data.presets.length > 0) {
          setPresets(data.presets);
          loadPreset(data.presets[0]);
        }
      })
      .catch(err => console.error("Error fetching presets:", err));

    fetch('/api/model-info')
      .then(res => res.json())
      .then(data => setModelInfo(data))
      .catch(err => console.error("Error fetching model info:", err));
  }, []);

  const loadPreset = (preset) => {
    setSelectedPresetId(preset.id);
    setFormData(prev => ({
      ...prev,
      ...preset.payload
    }));
  };

  const handleInputChange = (field, value) => {
    setSelectedPresetId(''); // clear active preset if custom edit
    setFormData(prev => ({
      ...prev,
      [field]: value
    }));
  };

  const runPrediction = async () => {
    setLoading(true);
    setError(null);
    try {
      const response = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(formData)
      });
      const data = await response.json();
      if (data.success) {
        setResult(data);
      } else {
        setError(data.error || "Failed to analyze packet");
      }
    } catch (err) {
      setError("Cannot reach Flask backend API at localhost:5001. Ensure app.py is running.");
    } finally {
      setLoading(false);
    }
  };

  const handleBatchUpload = async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    setBatchLoading(true);
    setBatchError(null);
    const bodyFormData = new FormData();
    bodyFormData.append('file', file);

    try {
      const response = await fetch('/api/predict-batch', {
        method: 'POST',
        body: bodyFormData
      });
      const data = await response.json();
      if (data.success) {
        setBatchResults(data);
      } else {
        setBatchError(data.error || "Batch processing failed.");
      }
    } catch (err) {
      setBatchError("Failed to upload and scan batch file. Ensure backend is running.");
    } finally {
      setBatchLoading(false);
    }
  };

  return (
    <div className="app-container">
      {/* Top Header */}
      <header className="header">
        <div className="brand">
          <div className="logo-badge">
            <ShieldAlert size={26} />
          </div>
          <div>
            <h1>Hybrid NIDS Telemetry Console</h1>
            <p>Tri-Model Defense: Tuned XGBoost (70%) + Deep ANN (15%) + Deep Autoencoder (15%)</p>
          </div>
        </div>
      </header>

      {/* Navigation Tabs */}
      <nav className="tabs">
        <button 
          className={`tab-btn ${activeTab === 'inspector' ? 'active' : ''}`}
          onClick={() => setActiveTab('inspector')}
        >
          <Activity size={18} />
          Live Threat Inspector
        </button>
        <button 
          className={`tab-btn ${activeTab === 'batch' ? 'active' : ''}`}
          onClick={() => setActiveTab('batch')}
        >
          <FileSpreadsheet size={18} />
          Batch CSV Scanner
        </button>
        <button 
          className={`tab-btn ${activeTab === 'benchmarks' ? 'active' : ''}`}
          onClick={() => setActiveTab('benchmarks')}
        >
          <BarChart3 size={18} />
          Model Benchmarks & Metrics
        </button>
      </nav>

      {/* TAB 1: LIVE THREAT INSPECTOR */}
      {activeTab === 'inspector' && (
        <div className="grid-2">
          {/* Left Column: Packet Input Controls */}
          <div className="card">
            <div className="card-title">
              <span>Packet Telemetry Input</span>
              <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>RFC-Compliant</span>
            </div>
            <p className="card-subtitle">
              Select an authentic network signature preset or modify individual parameters below.
            </p>

            {/* Presets */}
            <div className="presets-group">
              <span className="form-label">Attack & Traffic Presets:</span>
              <div className="preset-pills">
                {presets.map(p => (
                  <div 
                    key={p.id}
                    className={`preset-pill ${selectedPresetId === p.id ? 'active' : ''}`}
                    onClick={() => loadPreset(p)}
                  >
                    <span className="pill-title">{p.name}</span>
                    <span className="pill-cat">{p.category}</span>
                  </div>
                ))}
              </div>
            </div>

            {/* Telemetry Input Form */}
            <div className="form-grid">
              <div className="form-group">
                <label className="form-label">Protocol Type</label>
                <select 
                  className="form-select"
                  value={formData.protocol_type}
                  onChange={(e) => handleInputChange('protocol_type', e.target.value)}
                >
                  <option value="tcp">TCP</option>
                  <option value="udp">UDP</option>
                  <option value="icmp">ICMP</option>
                </select>
              </div>

              <div className="form-group">
                <label className="form-label">Network Service</label>
                <input 
                  type="text" 
                  className="form-input"
                  value={formData.service}
                  onChange={(e) => handleInputChange('service', e.target.value)}
                />
              </div>

              <div className="form-group">
                <label className="form-label">Connection Flag</label>
                <select 
                  className="form-select"
                  value={formData.flag}
                  onChange={(e) => handleInputChange('flag', e.target.value)}
                >
                  <option value="SF">SF (Established)</option>
                  <option value="REJ">REJ (Rejected)</option>
                  <option value="S0">S0 (SYN No ACK)</option>
                  <option value="RSTR">RSTR (Reset Est.)</option>
                  <option value="RSTO">RSTO (Reset Origin)</option>
                  <option value="SH">SH (Half-Open)</option>
                </select>
              </div>

              <div className="form-group">
                <label className="form-label">Duration (sec)</label>
                <input 
                  type="number" 
                  className="form-input"
                  value={formData.duration}
                  onChange={(e) => handleInputChange('duration', Number(e.target.value))}
                />
              </div>

              <div className="form-group">
                <label className="form-label">Source Bytes</label>
                <input 
                  type="number" 
                  className="form-input"
                  value={formData.src_bytes}
                  onChange={(e) => handleInputChange('src_bytes', Number(e.target.value))}
                />
              </div>

              <div className="form-group">
                <label className="form-label">Destination Bytes</label>
                <input 
                  type="number" 
                  className="form-input"
                  value={formData.dst_bytes}
                  onChange={(e) => handleInputChange('dst_bytes', Number(e.target.value))}
                />
              </div>

              <div className="form-group">
                <label className="form-label">Connection Count</label>
                <input 
                  type="number" 
                  className="form-input"
                  value={formData.count}
                  onChange={(e) => handleInputChange('count', Number(e.target.value))}
                />
              </div>

              <div className="form-group">
                <label className="form-label">Service Count</label>
                <input 
                  type="number" 
                  className="form-input"
                  value={formData.srv_count}
                  onChange={(e) => handleInputChange('srv_count', Number(e.target.value))}
                />
              </div>

              <div className="form-group">
                <label className="form-label">Dst Host Srv Count</label>
                <input 
                  type="number" 
                  className="form-input"
                  value={formData.dst_host_srv_count}
                  onChange={(e) => handleInputChange('dst_host_srv_count', Number(e.target.value))}
                />
              </div>

              <div className="form-group">
                <label className="form-label">Dst Host Same Srv Rate</label>
                <input 
                  type="number" 
                  step="0.01"
                  className="form-input"
                  value={formData.dst_host_same_srv_rate}
                  onChange={(e) => handleInputChange('dst_host_same_srv_rate', Number(e.target.value))}
                />
              </div>
            </div>

            <button 
              className="analyze-btn" 
              onClick={runPrediction}
              disabled={loading}
            >
              {loading ? (
                <>
                  <RefreshCw size={18} className="animate-spin" />
                  Classifying via Tri-Model Ensemble...
                </>
              ) : (
                <>
                  <Cpu size={18} />
                  Analyze Threat Signature
                </>
              )}
            </button>

            {error && (
              <div style={{ marginTop: '14px', color: 'var(--color-threat)', fontSize: '0.85rem' }}>
                <AlertTriangle size={16} style={{ display: 'inline', marginRight: '6px' }} />
                {error}
              </div>
            )}
          </div>

          {/* Right Column: Classification Results & Voting Breakdown */}
          <div>
            {result ? (
              <>
                {/* Result Status Banner */}
                <div className={`result-banner ${result.is_anomaly ? 'threat' : 'safe'}`}>
                  <div className="result-left">
                    <div className="result-icon">
                      {result.is_anomaly ? <ShieldAlert size={30} /> : <ShieldCheck size={30} />}
                    </div>
                    <div>
                      <span className="result-tag">
                        {result.is_anomaly ? `CRITICAL THREAT • ${result.severity}` : 'STATUS NORMAL • VERIFIED SAFE'}
                      </span>
                      <h2 className="result-title">
                        {result.is_anomaly ? 'Malicious Intrusion Detected' : 'Benign Network Traffic'}
                      </h2>
                    </div>
                  </div>

                  <div className="result-metrics">
                    <div className="conf-val">{result.confidence_percentage}%</div>
                    <div className="conf-lbl">Ensemble Confidence</div>
                  </div>
                </div>

                {/* Individual Model Voting Contribution */}
                <div className="card">
                  <div className="card-title">
                    <span>Ensemble Consensus Breakdown</span>
                    <span style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                      Total Anomaly Score: {result.ensemble_anomaly_score}
                    </span>
                  </div>
                  <p className="card-subtitle">
                    Independent probability assessments from tree-based boosting, deep learning, and reconstruction bottleneck.
                  </p>

                  <div className="models-grid">
                    {/* XGBoost */}
                    <div className="model-card">
                      <div className="model-card-header">
                        <div>
                          <div className="model-name">Tuned XGBoost</div>
                          <div className="model-role">Supervised Gradient Boost</div>
                        </div>
                        <span className="model-badge-pill">70% Weight</span>
                      </div>
                      <div className="model-score">
                        {(result.breakdown.xgboost.anomaly_probability * 100).toFixed(1)}%
                      </div>
                      <div className="progress-bar-bg">
                        <div 
                          className="progress-bar-fill fill-xgb" 
                          style={{ width: `${result.breakdown.xgboost.anomaly_probability * 100}%` }}
                        ></div>
                      </div>
                      <div className="model-meta">
                        <span>Ensemble Share:</span>
                        <b>+{result.breakdown.xgboost.weighted_contribution.toFixed(3)}</b>
                      </div>
                    </div>

                    {/* Deep ANN */}
                    <div className="model-card">
                      <div className="model-card-header">
                        <div>
                          <div className="model-name">Deep ANN</div>
                          <div className="model-role">Multi-Layer Perceptron</div>
                        </div>
                        <span className="model-badge-pill">15% Weight</span>
                      </div>
                      <div className="model-score">
                        {(result.breakdown.deep_ann.anomaly_probability * 100).toFixed(1)}%
                      </div>
                      <div className="progress-bar-bg">
                        <div 
                          className="progress-bar-fill fill-ann" 
                          style={{ width: `${result.breakdown.deep_ann.anomaly_probability * 100}%` }}
                        ></div>
                      </div>
                      <div className="model-meta">
                        <span>Ensemble Share:</span>
                        <b>+{result.breakdown.deep_ann.weighted_contribution.toFixed(3)}</b>
                      </div>
                    </div>

                    {/* Autoencoder */}
                    <div className="model-card">
                      <div className="model-card-header">
                        <div>
                          <div className="model-name">Autoencoder</div>
                          <div className="model-role">Zero-Day Anomaly MSE</div>
                        </div>
                        <span className="model-badge-pill">15% Weight</span>
                      </div>
                      <div className="model-score">
                        {(result.breakdown.deep_autoencoder.anomaly_probability * 100).toFixed(1)}%
                      </div>
                      <div className="progress-bar-bg">
                        <div 
                          className="progress-bar-fill fill-ae" 
                          style={{ width: `${result.breakdown.deep_autoencoder.anomaly_probability * 100}%` }}
                        ></div>
                      </div>
                      <div className="model-meta">
                        <span>Recon MSE: {result.breakdown.deep_autoencoder.reconstruction_mse}</span>
                        <b>+{result.breakdown.deep_autoencoder.weighted_contribution.toFixed(3)}</b>
                      </div>
                    </div>
                  </div>
                </div>
              </>
            ) : (
              <div className="card" style={{ textAlign: 'center', padding: '60px 20px' }}>
                <Activity size={48} style={{ color: 'var(--text-muted)', marginBottom: '16px' }} />
                <h3>No Telemetry Analyzed Yet</h3>
                <p style={{ color: 'var(--text-secondary)', marginTop: '8px', maxWidth: '380px', margin: '8px auto 0' }}>
                  Choose an attack or normal preset on the left and click <b>Analyze Threat Signature</b> to view real-time ensemble inference.
                </p>
              </div>
            )}
          </div>
        </div>
      )}

      {/* TAB 2: BATCH CSV SCANNER */}
      {activeTab === 'batch' && (
        <div className="card">
          <div className="card-title">
            <span>High-Throughput Packet Batch Scanner</span>
            <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>CSV Network Logs</span>
          </div>
          <p className="card-subtitle">
            Upload exported network capture logs (e.g. data/networkintrusion.csv) to run high-speed parallel classification.
          </p>

          <label className="upload-dropzone">
            <input 
              type="file" 
              accept=".csv" 
              onChange={handleBatchUpload}
              style={{ display: 'none' }}
              disabled={batchLoading}
            />
            <Upload size={36} className="upload-icon" />
            <div style={{ fontWeight: 700, fontSize: '1rem', marginBottom: '4px' }}>
              {batchLoading ? "Processing Network Telemetry Packets..." : "Click or Drag CSV File to Audit"}
            </div>
            <div style={{ color: 'var(--text-muted)', fontSize: '0.82rem' }}>
              Supports standard KDDCup / NSL-KDD network intrusion formats up to 1,000 packets per burst
            </div>
          </label>

          {batchError && (
            <div style={{ marginTop: '16px', color: 'var(--color-threat)', fontSize: '0.88rem' }}>
              <AlertTriangle size={16} style={{ display: 'inline', marginRight: '6px' }} />
              {batchError}
            </div>
          )}

          {batchResults && (
            <div style={{ marginTop: '24px' }}>
              {/* Summary Stats */}
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: '14px', marginBottom: '20px' }}>
                <div className="model-card">
                  <div className="model-role">TOTAL SCANNED</div>
                  <div className="model-score">{batchResults.total_packets}</div>
                </div>
                <div className="model-card" style={{ borderColor: 'rgba(239, 68, 68, 0.4)' }}>
                  <div className="model-role" style={{ color: 'var(--color-threat)' }}>ANOMALIES DETECTED</div>
                  <div className="model-score" style={{ color: 'var(--color-threat)' }}>{batchResults.anomalies_detected}</div>
                </div>
                <div className="model-card" style={{ borderColor: 'rgba(16, 185, 129, 0.4)' }}>
                  <div className="model-role" style={{ color: 'var(--color-safe)' }}>BENIGN TRAFFIC</div>
                  <div className="model-score" style={{ color: 'var(--color-safe)' }}>{batchResults.normal_packets}</div>
                </div>
                <div className="model-card">
                  <div className="model-role">THREAT RATE</div>
                  <div className="model-score">{batchResults.threat_rate_percentage}%</div>
                </div>
              </div>

              {/* Sample Table */}
              <div className="table-responsive">
                <table className="custom-table">
                  <thead>
                    <tr>
                      <th>#</th>
                      <th>PREDICTION</th>
                      <th>CONFIDENCE</th>
                      <th>XGB PROB</th>
                      <th>ANN PROB</th>
                      <th>AE RECON MSE</th>
                      <th>GROUND TRUTH</th>
                    </tr>
                  </thead>
                  <tbody>
                    {batchResults.sample_results.map(row => (
                      <tr key={row.packet_index}>
                        <td style={{ fontFamily: 'var(--font-mono)' }}>{row.packet_index}</td>
                        <td>
                          <span className={`badge ${row.is_anomaly ? 'badge-threat' : 'badge-safe'}`}>
                            {row.prediction.toUpperCase()}
                          </span>
                        </td>
                        <td style={{ fontFamily: 'var(--font-mono)' }}>{row.confidence}%</td>
                        <td style={{ fontFamily: 'var(--font-mono)' }}>{row.xgb_prob}</td>
                        <td style={{ fontFamily: 'var(--font-mono)' }}>{row.ann_prob}</td>
                        <td style={{ fontFamily: 'var(--font-mono)' }}>{row.ae_mse}</td>
                        <td>
                          {row.ground_truth ? (
                            <span style={{ color: row.is_correct ? 'var(--color-safe)' : 'var(--color-threat)', fontWeight: 600 }}>
                              {row.ground_truth} {row.is_correct ? '✓' : '✗'}
                            </span>
                          ) : '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      {/* TAB 3: MODEL BENCHMARKS */}
      {activeTab === 'benchmarks' && (
        <div className="card">
          <div className="card-title">
            <span>Rigorous Model Benchmarking & Performance Comparison</span>
            <span style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>Evaluated on Held-Out Test Set (4,509 Packets)</span>
          </div>
          <p className="card-subtitle">
            All models evaluated under strict zero-leakage conditions and ranked by Anomaly F1-Score.
          </p>

          <div className="table-responsive">
            <table className="custom-table">
              <thead>
                <tr>
                  <th>MODEL STAGE</th>
                  <th>ACCURACY</th>
                  <th>ANOMALY PRECISION</th>
                  <th>ANOMALY RECALL</th>
                  <th>ANOMALY F1 SCORE</th>
                  <th>KEY ARCHITECTURAL BENEFIT</th>
                </tr>
              </thead>
              <tbody>
                <tr style={{ background: 'rgba(56, 189, 248, 0.08)' }}>
                  <td><b>GridSearchCV Tuned XGBoost</b></td>
                  <td><b>98.80%</b></td>
                  <td>98.68%</td>
                  <td>99.22%</td>
                  <td><b>0.9895</b></td>
                  <td>Optimal tree parameters tuned specifically on Anomaly F1</td>
                </tr>
                <tr style={{ background: 'rgba(99, 102, 241, 0.08)' }}>
                  <td><b>Hybrid Ensemble (XGB + ANN + AE)</b></td>
                  <td>98.69%</td>
                  <td>98.42%</td>
                  <td style={{ color: 'var(--color-safe)', fontWeight: 800 }}>99.30% (Highest)</td>
                  <td>0.9886</td>
                  <td>Catches the most attacks; Autoencoder guards against zero-days</td>
                </tr>
                <tr>
                  <td>Baseline XGBoost (All 113 Features)</td>
                  <td>98.74%</td>
                  <td>98.64%</td>
                  <td>99.14%</td>
                  <td>0.9889</td>
                  <td>Baseline gradient boosting across entire one-hot feature space</td>
                </tr>
                <tr>
                  <td>Selected Feature XGBoost (24 Features)</td>
                  <td>98.65%</td>
                  <td>98.49%</td>
                  <td>99.14%</td>
                  <td>0.9882</td>
                  <td>78.8% feature reduction with identical recall & fast inference</td>
                </tr>
                <tr>
                  <td>RandomizedSearchCV Tuned XGBoost</td>
                  <td>98.67%</td>
                  <td>98.57%</td>
                  <td>99.10%</td>
                  <td>0.9883</td>
                  <td>Stochastic parameter search across 10 random distributions</td>
                </tr>
                <tr>
                  <td>Deep ANN (Supervised DL)</td>
                  <td>96.96%</td>
                  <td>95.92%</td>
                  <td>98.87%</td>
                  <td>0.9737</td>
                  <td>Deep non-linear feature abstractions via 128-64-32 layers</td>
                </tr>
                <tr>
                  <td>Deep Autoencoder (Unsupervised DL)</td>
                  <td>68.22%</td>
                  <td>88.52%</td>
                  <td>50.76%</td>
                  <td>0.6452</td>
                  <td>Zero-day threat detector trained exclusively on benign traffic</td>
                </tr>
              </tbody>
            </table>
          </div>

          <div style={{ marginTop: '28px', display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '16px' }}>
            <div className="model-card">
              <div className="model-name">Why Hybrid Ensemble Recall Matters</div>
              <p style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', marginTop: '6px' }}>
                In intrusion detection, False Negatives (missed attacks) are critical failures. The Hybrid Ensemble achieves the highest Anomaly Recall (<b>99.30%</b>), missing fewer attacks than any solo algorithm.
              </p>
            </div>
            <div className="model-card">
              <div className="model-name">Zero Feature-Selection Leakage</div>
              <p style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', marginTop: '6px' }}>
                Features were selected strictly within sub-training folds, and ensemble weights were calibrated on holdout sets before final production deployment.
              </p>
            </div>
            <div className="model-card">
              <div className="model-name">Unsupervised Zero-Day Detection</div>
              <p style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', marginTop: '6px' }}>
                Because the Autoencoder is trained only on normal packets, any novel exploit causes reconstruction error spikes, flagging unseen anomalies that supervised trees might miss.
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

