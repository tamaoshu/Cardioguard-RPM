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
import java.util.Map;
import java.util.UUID;
import org.hibernate.annotations.JdbcTypeCode;
import org.hibernate.type.SqlTypes;

@Entity
@Table(name = "clinical_reports")
public class ClinicalReport {

    @Id
    @GeneratedValue(strategy = GenerationType.UUID)
    private UUID id;

    @ManyToOne(fetch = FetchType.LAZY, optional = false)
    @JoinColumn(name = "patient_id", nullable = false)
    private PatientProfile patient;

    @ManyToOne(fetch = FetchType.LAZY, optional = false)
    @JoinColumn(name = "doctor_id", nullable = false)
    private User doctor;

    @Column(name = "soap_summary_text", nullable = false, columnDefinition = "TEXT")
    private String soapSummaryText;

    @JdbcTypeCode(SqlTypes.JSON)
    @Column(name = "session_metrics_json", nullable = false, columnDefinition = "jsonb")
    private Map<String, Object> sessionMetricsJson;

    @Column(name = "created_at")
    private OffsetDateTime createdAt;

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

    public User getDoctor() {
        return doctor;
    }

    public void setDoctor(User doctor) {
        this.doctor = doctor;
    }

    public String getSoapSummaryText() {
        return soapSummaryText;
    }

    public void setSoapSummaryText(String soapSummaryText) {
        this.soapSummaryText = soapSummaryText;
    }

    public Map<String, Object> getSessionMetricsJson() {
        return sessionMetricsJson;
    }

    public void setSessionMetricsJson(Map<String, Object> sessionMetricsJson) {
        this.sessionMetricsJson = sessionMetricsJson;
    }

    public OffsetDateTime getCreatedAt() {
        return createdAt;
    }

    public void setCreatedAt(OffsetDateTime createdAt) {
        this.createdAt = createdAt;
    }
}
