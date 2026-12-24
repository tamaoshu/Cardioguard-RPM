package ua.ztu.cardioguard.domain;

import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.FetchType;
import jakarta.persistence.GeneratedValue;
import jakarta.persistence.GenerationType;
import jakarta.persistence.Id;
import jakarta.persistence.JoinColumn;
import jakarta.persistence.ManyToOne;
import jakarta.persistence.Table;
import java.time.OffsetDateTime;
import java.util.UUID;

@Entity
@Table(name = "clinical_alerts")
public class ClinicalAlert {

    @Id
    @GeneratedValue(strategy = GenerationType.UUID)
    private UUID id;

    @ManyToOne(fetch = FetchType.LAZY, optional = false)
    @JoinColumn(name = "patient_id", nullable = false)
    private PatientProfile patient;

    @Column(name = "detected_class", nullable = false, length = 64)
    private String detectedClass;

    @Column(nullable = false)
    private double confidence;

    @Column(name = "hr_bpm", nullable = false)
    private double hrBpm;

    @Column(name = "sdnn_ms", nullable = false)
    private double sdnnMs;

    @Column(name = "rmssd_ms", nullable = false)
    private double rmssdMs;

    @Column(name = "sqi_score", nullable = false)
    private double sqiScore;

    @Column(nullable = false)
    private boolean acknowledged = false;

    @ManyToOne(fetch = FetchType.LAZY)
    @JoinColumn(name = "acknowledged_by")
    private User acknowledgedBy;

    @Column(name = "created_at")
    private OffsetDateTime createdAt;

    @Column(name = "last_triggered_at", nullable = false)
    private OffsetDateTime lastTriggeredAt;

    @Column(name = "trigger_count", nullable = false)
    private int triggerCount = 1;

    @Column(name = "max_confidence", nullable = false)
    private double maxConfidence;

    public UUID getId() {
        return id;
    }

    public void setId(UUID id) {
        this.id = id;
    }

    public PatientProfile getPatient() {
        return patient;
    }

    public void setPatient(PatientProfile patient) {
        this.patient = patient;
    }

    public String getDetectedClass() {
        return detectedClass;
    }

    public void setDetectedClass(String detectedClass) {
        this.detectedClass = detectedClass;
    }

    public double getConfidence() {
        return confidence;
    }

    public void setConfidence(double confidence) {
        this.confidence = confidence;
    }

    public double getHrBpm() {
        return hrBpm;
    }

    public void setHrBpm(double hrBpm) {
        this.hrBpm = hrBpm;
    }

    public double getSdnnMs() {
        return sdnnMs;
    }

    public void setSdnnMs(double sdnnMs) {
        this.sdnnMs = sdnnMs;
    }

    public double getRmssdMs() {
        return rmssdMs;
    }

    public void setRmssdMs(double rmssdMs) {
        this.rmssdMs = rmssdMs;
    }

    public double getSqiScore() {
        return sqiScore;
    }

    public void setSqiScore(double sqiScore) {
        this.sqiScore = sqiScore;
    }

    public boolean isAcknowledged() {
        return acknowledged;
    }

    public void setAcknowledged(boolean acknowledged) {
        this.acknowledged = acknowledged;
    }

    public User getAcknowledgedBy() {
        return acknowledgedBy;
    }

    public void setAcknowledgedBy(User acknowledgedBy) {
        this.acknowledgedBy = acknowledgedBy;
    }

    public OffsetDateTime getCreatedAt() {
        return createdAt;
    }

    public void setCreatedAt(OffsetDateTime createdAt) {
        this.createdAt = createdAt;
    }

    public OffsetDateTime getLastTriggeredAt() {
        return lastTriggeredAt;
    }

    public void setLastTriggeredAt(OffsetDateTime lastTriggeredAt) {
        this.lastTriggeredAt = lastTriggeredAt;
    }

    public int getTriggerCount() {
        return triggerCount;
    }

    public void setTriggerCount(int triggerCount) {
        this.triggerCount = triggerCount;
    }

    public double getMaxConfidence() {
        return maxConfidence;
    }

    public void setMaxConfidence(double maxConfidence) {
        this.maxConfidence = maxConfidence;
    }
}
