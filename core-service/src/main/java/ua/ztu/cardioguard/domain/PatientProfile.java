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
@Table(name = "patient_profiles")
public class PatientProfile {

    @Id
    @GeneratedValue(strategy = GenerationType.UUID)
    private UUID id;

    @ManyToOne(fetch = FetchType.LAZY, optional = false)
    @JoinColumn(name = "assigned_doctor_id", nullable = false)
    private User assignedDoctor;

    @Column(name = "telemetry_token", nullable = false, unique = true)
    private UUID telemetryToken;

    @Column(name = "encrypted_full_name", nullable = false, columnDefinition = "BYTEA")
    private byte[] encryptedFullName;

    @Column(name = "encrypted_medical_history", columnDefinition = "BYTEA")
    private byte[] encryptedMedicalHistory;

    @Column(name = "birth_year", nullable = false)
    private int birthYear;

    @Column(name = "biological_sex", nullable = false, length = 16)
    private String biologicalSex;

    @Column(name = "alert_threshold", nullable = false)
    private double alertThreshold = 0.70;

    @Column(name = "created_at")
    private OffsetDateTime createdAt;

    public UUID getId() {
        return id;
    }

    public void setId(UUID id) {
        this.id = id;
    }

    public User getAssignedDoctor() {
        return assignedDoctor;
    }

    public void setAssignedDoctor(User assignedDoctor) {
        this.assignedDoctor = assignedDoctor;
    }

    public UUID getTelemetryToken() {
        return telemetryToken;
    }

    public void setTelemetryToken(UUID telemetryToken) {
        this.telemetryToken = telemetryToken;
    }

    public byte[] getEncryptedFullName() {
        return encryptedFullName;
    }

    public void setEncryptedFullName(byte[] encryptedFullName) {
        this.encryptedFullName = encryptedFullName;
    }

    public byte[] getEncryptedMedicalHistory() {
        return encryptedMedicalHistory;
    }

    public void setEncryptedMedicalHistory(byte[] encryptedMedicalHistory) {
        this.encryptedMedicalHistory = encryptedMedicalHistory;
    }

    public int getBirthYear() {
        return birthYear;
    }

    public void setBirthYear(int birthYear) {
        this.birthYear = birthYear;
    }

    public String getBiologicalSex() {
        return biologicalSex;
    }

    public void setBiologicalSex(String biologicalSex) {
        this.biologicalSex = biologicalSex;
    }

    public double getAlertThreshold() {
        return alertThreshold;
    }

    public void setAlertThreshold(double alertThreshold) {
        this.alertThreshold = alertThreshold;
    }

    public OffsetDateTime getCreatedAt() {
        return createdAt;
    }

    public void setCreatedAt(OffsetDateTime createdAt) {
        this.createdAt = createdAt;
    }
}
