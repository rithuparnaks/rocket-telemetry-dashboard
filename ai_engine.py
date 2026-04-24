import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

# ── ANOMALY DETECTOR CLASS ────────────────────────────────────────────────────
class RocketAnomalyDetector:
    """
    AI engine for real-time rocket telemetry anomaly detection.
    Uses Isolation Forest — the same family of algorithms used in
    aerospace health monitoring systems.
    """

    def __init__(self):
        self.model        = IsolationForest(
            n_estimators=100,       # number of trees
            contamination=0.08,     # expect ~8% anomalies
            random_state=42,
            warm_start=False
        )
        self.scaler       = StandardScaler()
        self.is_trained   = False
        self.anomaly_log  = []       # stores all detected anomalies
        self.score_history = []      # stores anomaly scores over time

    # ── GENERATE TRAINING DATA ────────────────────────────────────────────────
    def _generate_training_data(self):
        """
        Simulate 500 'normal flight' data points so the model
        knows what healthy telemetry looks like before launch.
        """
        np.random.seed(42)
        n = 500
        t = np.linspace(0, 120, n)

        altitude    = 0.5 * 9.8 * t**2 + np.random.normal(0, 80,  n)
        velocity    = 9.8 * t            + np.random.normal(0, 8,   n)
        fuel        = 100 - t * 0.6      + np.random.normal(0, 0.5, n)
        engine_temp = 800 + t * 35       + np.random.normal(0, 25,  n)
        vibration   = 0.4                + np.random.normal(0, 0.1, n)

        # Clamp to realistic ranges
        altitude    = np.clip(altitude,    0,    None)
        velocity    = np.clip(velocity,    0,    None)
        fuel        = np.clip(fuel,        0,    100)
        engine_temp = np.clip(engine_temp, 800,  4000)
        vibration   = np.clip(vibration,   0,    None)

        return np.column_stack([altitude, velocity, fuel, engine_temp, vibration])

    # ── TRAIN ─────────────────────────────────────────────────────────────────
    def train(self):
        """Pre-train on synthetic normal flight data."""
        X_train = self._generate_training_data()
        X_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_scaled)
        self.is_trained = True
        return True

    # ── PREDICT ───────────────────────────────────────────────────────────────
    def predict(self, altitude, velocity, fuel, engine_temp, vibration, mission_time):
        """
        Score a single telemetry snapshot.
        Returns a dict with anomaly flag, score, confidence, and explanation.
        """
        if not self.is_trained:
            self.train()

        # Build feature vector
        X = np.array([[altitude, velocity, fuel, engine_temp, vibration]])
        X_scaled = self.scaler.transform(X)

        # Isolation Forest: -1 = anomaly, +1 = normal
        prediction   = self.model.predict(X_scaled)[0]
        raw_score    = self.model.score_samples(X_scaled)[0]

        # Convert raw score to 0-100 anomaly confidence
        # More negative = more anomalous
        anomaly_confidence = round(min(100, max(0, (-raw_score - 0.3) * 200)), 1)
        is_anomaly         = (prediction == -1)

        # ── RULE-BASED EXPLANATIONS (on top of ML) ────────────────────────────
        reasons = []
        severity = "NOMINAL"

        if fuel < 10:
            reasons.append("🚨 CRITICAL: Fuel below 10% — engine cutoff imminent")
            severity = "CRITICAL"
        elif fuel < 25:
            reasons.append("⚠️ WARNING: Fuel below 25% — monitor closely")
            severity = "WARNING" if severity != "CRITICAL" else severity

        if engine_temp > 3800:
            reasons.append("🚨 CRITICAL: Engine temperature exceeding safe threshold (3800K)")
            severity = "CRITICAL"
        elif engine_temp > 3400:
            reasons.append("⚠️ WARNING: Engine temperature elevated (>3400K)")
            severity = "WARNING" if severity != "CRITICAL" else severity

        if vibration > 1.2:
            reasons.append("🚨 CRITICAL: Extreme vibration — structural risk")
            severity = "CRITICAL"
        elif vibration > 0.8:
            reasons.append("⚠️ WARNING: High vibration detected (>0.8g)")
            severity = "WARNING" if severity != "CRITICAL" else severity

        if velocity > 7800:
            reasons.append("✅ INFO: Orbital velocity achieved (>7800 m/s)")

        if is_anomaly and not reasons:
            reasons.append("🤖 ML DETECTION: Unusual telemetry pattern detected by Isolation Forest")
            severity = "WARNING" if severity == "NOMINAL" else severity

        if not reasons:
            reasons.append("✅ All systems nominal — telemetry within expected bounds")

        # ── LOG THE ANOMALY ───────────────────────────────────────────────────
        if is_anomaly or severity != "NOMINAL":
            self.anomaly_log.append({
                "time":       mission_time,
                "severity":   severity,
                "reason":     reasons[0],
                "altitude":   altitude,
                "velocity":   velocity,
                "fuel":       fuel,
                "temp":       engine_temp,
                "vibration":  vibration,
                "confidence": anomaly_confidence
            })

        self.score_history.append(anomaly_confidence)
        if len(self.score_history) > 120:
            self.score_history = self.score_history[-120:]

        return {
            "is_anomaly":   is_anomaly,
            "severity":     severity,
            "confidence":   anomaly_confidence,
            "reasons":      reasons,
            "raw_score":    round(raw_score, 4),
            "prediction":   prediction
        }

    def get_anomaly_log(self):
        return pd.DataFrame(self.anomaly_log) if self.anomaly_log else pd.DataFrame()

    def get_score_history(self):
        return self.score_history

    def reset(self):
        self.anomaly_log   = []
        self.score_history = []
        # Keep model trained — no need to retrain on reset