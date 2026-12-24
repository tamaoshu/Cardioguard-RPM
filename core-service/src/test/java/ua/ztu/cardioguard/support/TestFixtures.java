package ua.ztu.cardioguard.support;

import java.time.OffsetDateTime;
import java.time.ZoneOffset;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import ua.ztu.cardioguard.config.CardioguardProperties;
import ua.ztu.cardioguard.domain.ClinicalAlert;
import ua.ztu.cardioguard.domain.ClinicalReport;
import ua.ztu.cardioguard.domain.PatientProfile;
import ua.ztu.cardioguard.domain.Role;
import ua.ztu.cardioguard.domain.User;
import ua.ztu.cardioguard.dto.TelemetryDtos.AnalysisBlock;
import ua.ztu.cardioguard.dto.TelemetryDtos.ProcessedMessage;
import ua.ztu.cardioguard.dto.TelemetryDtos.WaveformChunk;
import ua.ztu.cardioguard.security.UserPrincipal;

public final class TestFixtures {

    public static final UUID DEMO_TELEMETRY_TOKEN =
            UUID.fromString("9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d");

    private TestFixtures() {
    }

    public static CardioguardProperties properties() {
        return new CardioguardProperties(
                "test-pii-encryption-key-32bytes!!",
                new CardioguardProperties.Jwt(
                        "cardioguard-test-jwt-secret-change-me-32b",
                        15,
                        24,
                        "refresh_token"
                ),
                new CardioguardProperties.Cors(
                        java.util.List.of("http://localhost:5173")
                ),
                new CardioguardProperties.Alert(0.35, 2, 0.45, 60L, 0.70),
                new CardioguardProperties.Seed(
                        false,
                        "doctor@cardioguard.local",
                        "Doctor123!",
                        "Demo Doctor",
                        "Demo Patient",
                        DEMO_TELEMETRY_TOKEN,
                        java.util.List.of()
                ),
                new CardioguardProperties.AiDsp("http://127.0.0.1:9", 1000),
                new CardioguardProperties.Influx("", "unused", "unused", "unused"),
                new CardioguardProperties.Soap(30)
        );
    }

    public static CardioguardProperties propertiesWithInflux() {
        return propertiesWithInflux("http://127.0.0.1:8086/");
    }

    public static CardioguardProperties propertiesWithInflux(String url) {
        CardioguardProperties base = properties();
        return new CardioguardProperties(
                base.piiEncryptionKey(),
                base.jwt(),
                base.cors(),
                base.alert(),
                base.seed(),
                base.aiDsp(),
                new CardioguardProperties.Influx(url, "token", "org", "bucket"),
                base.soap()
        );
    }

    public static CardioguardProperties propertiesWithSeed(
            boolean enabled,
            List<CardioguardProperties.SeedPatient> extraPatients
    ) {
        CardioguardProperties base = properties();
        return new CardioguardProperties(
                base.piiEncryptionKey(),
                base.jwt(),
                base.cors(),
                base.alert(),
                new CardioguardProperties.Seed(
                        enabled,
                        "doctor@cardioguard.local",
                        "Doctor123!",
                        "Demo Doctor",
                        "Demo Patient",
                        DEMO_TELEMETRY_TOKEN,
                        extraPatients
                ),
                base.aiDsp(),
                base.influx(),
                base.soap()
        );
    }

    public static User user(UUID id, String email, Role role) {
        User user = new User();
        user.setId(id);
        user.setEmail(email);
        user.setPasswordHash("$2a$12$hashed");
        user.setRole(role);
        user.setFullName(email);
        user.setCreatedAt(OffsetDateTime.now(ZoneOffset.UTC));
        return user;
    }

    public static UserPrincipal principal(User user) {
        return UserPrincipal.from(user);
    }

    public static PatientProfile patient(UUID id, User doctor, UUID telemetryToken, double threshold) {
        PatientProfile patient = new PatientProfile();
        patient.setId(id);
        patient.setAssignedDoctor(doctor);
        patient.setTelemetryToken(telemetryToken);
        patient.setEncryptedFullName(new byte[]{1, 2, 3});
        patient.setEncryptedMedicalHistory(new byte[]{4, 5, 6});
        patient.setBirthYear(1980);
        patient.setBiologicalSex("M");
        patient.setAlertThreshold(threshold);
        patient.setCreatedAt(OffsetDateTime.now(ZoneOffset.UTC));
        return patient;
    }

    public static ClinicalAlert alert(UUID id, PatientProfile patient) {
        ClinicalAlert alert = new ClinicalAlert();
        alert.setId(id);
        alert.setPatient(patient);
        alert.setDetectedClass("ARRHYTHMIA");
        alert.setConfidence(0.91);
        alert.setHrBpm(120.0);
        alert.setSdnnMs(40.0);
        alert.setRmssdMs(25.0);
        alert.setSqiScore(0.8);
        alert.setAcknowledged(false);
        OffsetDateTime now = OffsetDateTime.now(ZoneOffset.UTC);
        alert.setCreatedAt(now);
        alert.setLastTriggeredAt(now);
        alert.setTriggerCount(1);
        alert.setMaxConfidence(0.91);
        return alert;
    }

    public static ClinicalReport report(UUID id, PatientProfile patient, User doctor) {
        ClinicalReport report = new ClinicalReport();
        report.setId(id);
        report.setPatient(patient);
        report.setDoctor(doctor);
        report.setSoapSummaryText("S: ok\nO: HR 70\nA: sinus\nP: observe");
        report.setSessionMetricsJson(Map.of(
                "hr_bpm_mean", 70.0,
                "telemetry_token", patient.getTelemetryToken().toString(),
                "llm_source", "template"
        ));
        report.setCreatedAt(OffsetDateTime.now(ZoneOffset.UTC));
        return report;
    }

    public static ProcessedMessage processed(
            UUID token,
            boolean windowReady,
            double sqi,
            boolean alertBlocked,
            double pArrhythmia,
            String predictedClass
    ) {
        return processedAt(
                token,
                System.currentTimeMillis(),
                windowReady,
                sqi,
                alertBlocked,
                pArrhythmia,
                predictedClass
        );
    }

    public static ProcessedMessage processedAt(
            UUID token,
            long timestampMs,
            boolean windowReady,
            double sqi,
            boolean alertBlocked,
            double pArrhythmia,
            String predictedClass
    ) {
        AnalysisBlock analysis = new AnalysisBlock(
                windowReady,
                95.0,
                42.0,
                28.0,
                sqi,
                predictedClass,
                Map.of("NORMAL", 1.0 - pArrhythmia, "ARRHYTHMIA", pArrhythmia),
                "ARRHYTHMIA",
                true,
                12.5,
                alertBlocked,
                null
        );
        return new ProcessedMessage(
                token,
                timestampMs,
                new WaveformChunk(java.util.List.of(0.1, 0.2), java.util.List.of(0.1, 0.2)),
                analysis,
                "synthetic"
        );
    }
}
