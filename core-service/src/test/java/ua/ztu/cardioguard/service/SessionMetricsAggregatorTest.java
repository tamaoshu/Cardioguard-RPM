package ua.ztu.cardioguard.service;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import java.time.OffsetDateTime;
import java.time.ZoneOffset;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.web.client.RestTemplate;
import ua.ztu.cardioguard.domain.ClinicalAlert;
import ua.ztu.cardioguard.domain.PatientProfile;
import ua.ztu.cardioguard.domain.Role;
import ua.ztu.cardioguard.domain.User;
import ua.ztu.cardioguard.repository.ClinicalAlertRepository;
import ua.ztu.cardioguard.support.TestFixtures;

class SessionMetricsAggregatorTest {

    private ClinicalAlertRepository clinicalAlertRepository;
    private SessionMetricsAggregator aggregator;
    private PatientProfile patient;

    @BeforeEach
    void setUp() {
        clinicalAlertRepository = mock(ClinicalAlertRepository.class);
        aggregator = new SessionMetricsAggregator(
                clinicalAlertRepository,
                TestFixtures.properties(),
                mock(RestTemplate.class)
        );
        User doctor = TestFixtures.user(UUID.randomUUID(), "doc@test.local", Role.ROLE_DOCTOR);
        patient = TestFixtures.patient(UUID.randomUUID(), doctor, UUID.randomUUID(), 0.70);
    }

    @Test
    void aggregate_emptyAlerts_returnsZerosAndToken() {
        when(clinicalAlertRepository.findByPatientIdAndCreatedAtAfterOrderByCreatedAtAsc(
                eq(patient.getId()), any(OffsetDateTime.class)))
                .thenReturn(List.of());

        Map<String, Object> metrics = aggregator.aggregate(patient, 30);

        assertThat(metrics.get("metrics_source")).isEqualTo("clinical_alerts");
        assertThat(metrics.get("telemetry_token")).isEqualTo(patient.getTelemetryToken().toString());
        assertThat(metrics.get("window_count")).isEqualTo(0);
        assertThat(metrics.get("hr_bpm_mean")).isEqualTo(0.0);
        assertThat(metrics.get("dominant_class")).isEqualTo("UNKNOWN");
        assertThat(metrics).doesNotContainKeys("full_name", "patient_name", "email");
    }

    @Test
    void aggregate_fromAlerts_computesStatsWithoutPii() {
        ClinicalAlert a1 = TestFixtures.alert(UUID.randomUUID(), patient);
        a1.setHrBpm(80);
        a1.setSdnnMs(30);
        a1.setRmssdMs(20);
        a1.setSqiScore(0.7);
        a1.setDetectedClass("ARRHYTHMIA");
        a1.setCreatedAt(OffsetDateTime.now(ZoneOffset.UTC));

        ClinicalAlert a2 = TestFixtures.alert(UUID.randomUUID(), patient);
        a2.setHrBpm(100);
        a2.setSdnnMs(50);
        a2.setRmssdMs(40);
        a2.setSqiScore(0.9);
        a2.setDetectedClass("NOISE");
        a2.setCreatedAt(OffsetDateTime.now(ZoneOffset.UTC));

        when(clinicalAlertRepository.findByPatientIdAndCreatedAtAfterOrderByCreatedAtAsc(
                eq(patient.getId()), any(OffsetDateTime.class)))
                .thenReturn(List.of(a1, a2));

        Map<String, Object> metrics = aggregator.aggregate(patient, 30);

        assertThat(metrics.get("window_count")).isEqualTo(2);
        assertThat(metrics.get("hr_bpm_mean")).isEqualTo(90.0);
        assertThat(metrics.get("hr_bpm_min")).isEqualTo(80.0);
        assertThat(metrics.get("hr_bpm_max")).isEqualTo(100.0);
        assertThat(metrics.get("arrhythmia_episode_count")).isEqualTo(1);
        assertThat(metrics.get("noise_episode_count")).isEqualTo(1);
        assertThat(metrics.get("telemetry_token")).isEqualTo(patient.getTelemetryToken().toString());
        assertThat(metrics).doesNotContainKeys("full_name", "medical_history");
    }

    @Test
    void aggregate_clampsSessionMinutes() {
        when(clinicalAlertRepository.findByPatientIdAndCreatedAtAfterOrderByCreatedAtAsc(
                eq(patient.getId()), any(OffsetDateTime.class)))
                .thenReturn(List.of());

        Map<String, Object> tooLow = aggregator.aggregate(patient, 1);
        Map<String, Object> tooHigh = aggregator.aggregate(patient, 10_000);

        assertThat(tooLow.get("session_duration_min")).isEqualTo(5);
        assertThat(tooHigh.get("session_duration_min")).isEqualTo(24 * 60);
    }
}
