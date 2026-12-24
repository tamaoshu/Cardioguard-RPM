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
import org.springframework.http.HttpEntity;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.client.RestClientException;
import org.springframework.web.client.RestTemplate;
import ua.ztu.cardioguard.config.CardioguardProperties;
import ua.ztu.cardioguard.domain.ClinicalAlert;
import ua.ztu.cardioguard.domain.PatientProfile;
import ua.ztu.cardioguard.domain.Role;
import ua.ztu.cardioguard.domain.User;
import ua.ztu.cardioguard.repository.ClinicalAlertRepository;
import ua.ztu.cardioguard.support.TestFixtures;

class SessionMetricsAggregatorTest {

    private ClinicalAlertRepository clinicalAlertRepository;
    private RestTemplate restTemplate;
    private PatientProfile patient;

    @BeforeEach
    void setUp() {
        clinicalAlertRepository = mock(ClinicalAlertRepository.class);
        restTemplate = mock(RestTemplate.class);
        User doctor = TestFixtures.user(UUID.randomUUID(), "doc@test.local", Role.ROLE_DOCTOR);
        patient = TestFixtures.patient(UUID.randomUUID(), doctor, UUID.randomUUID(), 0.70);
    }

    private SessionMetricsAggregator aggregator(CardioguardProperties properties) {
        return new SessionMetricsAggregator(clinicalAlertRepository, properties, restTemplate);
    }

    @Test
    void aggregate_emptyAlerts_returnsZerosAndToken() {
        when(clinicalAlertRepository.findByPatientIdAndLastTriggeredAtGreaterThanEqualOrderByCreatedAtAsc(
                eq(patient.getId()), any(OffsetDateTime.class)))
                .thenReturn(List.of());

        Map<String, Object> metrics = aggregator(TestFixtures.properties()).aggregate(patient, 30);

        assertThat(metrics.get("metrics_source")).isEqualTo("clinical_alerts");
        assertThat(metrics.get("telemetry_token")).isEqualTo(patient.getTelemetryToken().toString());
        assertThat(metrics.get("window_count")).isEqualTo(0);
        assertThat(metrics.get("hr_bpm_mean")).isEqualTo(0.0);
        assertThat(metrics.get("dominant_class")).isEqualTo("UNKNOWN");
        assertThat(metrics).doesNotContainKeys("full_name", "patient_name", "email");
    }

    @Test
    void aggregate_includesOngoingEventStartedTwoHoursAgoWithRecentLastTrigger() {
        ClinicalAlert ongoing = TestFixtures.alert(UUID.randomUUID(), patient);
        OffsetDateTime now = OffsetDateTime.now(ZoneOffset.UTC);
        ongoing.setCreatedAt(now.minusHours(2));
        ongoing.setLastTriggeredAt(now.minusSeconds(10));
        ongoing.setTriggerCount(5);
        ongoing.setDetectedClass("ARRHYTHMIA");

        when(clinicalAlertRepository.findByPatientIdAndLastTriggeredAtGreaterThanEqualOrderByCreatedAtAsc(
                eq(patient.getId()), any(OffsetDateTime.class)))
                .thenReturn(List.of(ongoing));

        Map<String, Object> metrics = aggregator(TestFixtures.properties()).aggregate(patient, 30);

        assertThat(metrics.get("persisted_alert_count")).isEqualTo(1);
        assertThat(metrics.get("persisted_alert_trigger_count")).isEqualTo(5);
    }

    @Test
    void aggregate_fromAlerts_computesStatsWithoutPii() {
        ClinicalAlert a1 = TestFixtures.alert(UUID.randomUUID(), patient);
        a1.setHrBpm(80);
        a1.setSdnnMs(30);
        a1.setRmssdMs(20);
        a1.setSqiScore(0.7);
        a1.setDetectedClass("ARRHYTHMIA");
        a1.setTriggerCount(4);
        a1.setCreatedAt(OffsetDateTime.now(ZoneOffset.UTC));

        ClinicalAlert a2 = TestFixtures.alert(UUID.randomUUID(), patient);
        a2.setHrBpm(100);
        a2.setSdnnMs(50);
        a2.setRmssdMs(40);
        a2.setSqiScore(0.9);
        a2.setDetectedClass("NOISE");
        a2.setTriggerCount(2);
        a2.setCreatedAt(OffsetDateTime.now(ZoneOffset.UTC));

        ClinicalAlert a3 = TestFixtures.alert(UUID.randomUUID(), patient);
        a3.setHrBpm(90);
        a3.setDetectedClass(null);

        when(clinicalAlertRepository.findByPatientIdAndLastTriggeredAtGreaterThanEqualOrderByCreatedAtAsc(
                eq(patient.getId()), any(OffsetDateTime.class)))
                .thenReturn(List.of(a1, a2, a3));

        Map<String, Object> metrics = aggregator(TestFixtures.properties()).aggregate(patient, 30);

        assertThat(metrics.get("window_count")).isEqualTo(3);
        assertThat(metrics.get("persisted_alert_count")).isEqualTo(3);
        assertThat(metrics.get("persisted_alert_trigger_count")).isEqualTo(7);
        assertThat(metrics.get("hr_bpm_mean")).isEqualTo(90.0);
        assertThat(metrics.get("hr_bpm_min")).isEqualTo(80.0);
        assertThat(metrics.get("hr_bpm_max")).isEqualTo(100.0);
        assertThat(((Number) metrics.get("arrhythmia_episode_count")).intValue()).isEqualTo(1);
        assertThat(metrics.get("noise_episode_count")).isEqualTo(1);
        assertThat(metrics.get("telemetry_token")).isEqualTo(patient.getTelemetryToken().toString());
        assertThat(metrics).doesNotContainKeys("full_name", "medical_history");
    }

    @Test
    void aggregate_clampsSessionMinutes() {
        when(clinicalAlertRepository.findByPatientIdAndLastTriggeredAtGreaterThanEqualOrderByCreatedAtAsc(
                eq(patient.getId()), any(OffsetDateTime.class)))
                .thenReturn(List.of());

        Map<String, Object> tooLow = aggregator(TestFixtures.properties()).aggregate(patient, 1);
        Map<String, Object> tooHigh = aggregator(TestFixtures.properties()).aggregate(patient, 10_000);

        assertThat(tooLow.get("session_duration_min")).isEqualTo(5);
        assertThat(tooHigh.get("session_duration_min")).isEqualTo(24 * 60);
    }

    @Test
    void aggregate_prefersInfluxWhenWindowsPresent_andMergesAlertCounts() {
        ClinicalAlert arrhythmia = TestFixtures.alert(UUID.randomUUID(), patient);
        arrhythmia.setDetectedClass("CRITICAL_AFIB");
        arrhythmia.setTriggerCount(5);
        ClinicalAlert noise = TestFixtures.alert(UUID.randomUUID(), patient);
        noise.setDetectedClass("UNRELIABLE");
        noise.setTriggerCount(2);
        ClinicalAlert other = TestFixtures.alert(UUID.randomUUID(), patient);
        other.setDetectedClass("NORMAL");
        ClinicalAlert blank = TestFixtures.alert(UUID.randomUUID(), patient);
        blank.setDetectedClass(null);

        when(clinicalAlertRepository.findByPatientIdAndLastTriggeredAtGreaterThanEqualOrderByCreatedAtAsc(
                eq(patient.getId()), any(OffsetDateTime.class)))
                .thenReturn(List.of(arrhythmia, noise, other, blank));

        String csv = """
                #datatype,string,long,dateTime:RFC3339,string,string,double,string
                ,result,table,_time,_field,_value,predicted_class
                ,_result,0,2024-01-01T10:00:00Z,hr_bpm,72.5,NORMAL
                ,_result,0,2024-01-01T10:00:00Z,sdnn,40.0,NORMAL
                ,_result,0,2024-01-01T10:00:00Z,rmssd,25.0,NORMAL
                ,_result,0,2024-01-01T10:00:00Z,sqi,0.95,NORMAL
                ,_result,0,2024-01-01T10:05:00Z,hr_bpm,88.0,ARRHYTHMIA
                ,_result,0,2024-01-01T10:05:00Z,sdnn,55.0,ARRHYTHMIA
                ,_result,0,2024-01-01T10:05:00Z,rmssd,33.0,ARRHYTHMIA
                ,_result,0,2024-01-01T10:05:00Z,sqi,0.80,ARRHYTHMIA
                ,_result,0,2024-01-01T10:05:00Z,other_field,1.0,NOISE
                ,_result,0,not-a-ts,sdnn,bad,,
                short,row
                """;

        when(restTemplate.postForEntity(any(String.class), any(HttpEntity.class), eq(String.class)))
                .thenReturn(new ResponseEntity<>(csv, HttpStatus.OK));

        Map<String, Object> metrics = aggregator(TestFixtures.propertiesWithInflux()).aggregate(patient, 30);

        assertThat(metrics.get("metrics_source")).isEqualTo("influx");
        assertThat(metrics.get("window_count")).isEqualTo(2);
        assertThat(metrics.get("hr_bpm_mean")).isEqualTo(80.25);
        assertThat(metrics.get("hr_bpm_min")).isEqualTo(72.5);
        assertThat(metrics.get("hr_bpm_max")).isEqualTo(88.0);
        assertThat(metrics.get("dominant_class")).isIn("NORMAL", "ARRHYTHMIA");
        assertThat(((Number) metrics.get("arrhythmia_episode_count")).intValue()).isEqualTo(1);
        assertThat(((Number) metrics.get("noise_episode_count")).intValue()).isEqualTo(0);
        assertThat(metrics.get("observed_span_min")).isEqualTo(5.0);
        assertThat(metrics.get("persisted_alert_count")).isEqualTo(4);
        assertThat(metrics.get("persisted_alert_trigger_count")).isEqualTo(9);
        assertThat(metrics.get("telemetry_token")).isEqualTo(patient.getTelemetryToken().toString());
        assertThat(metrics.get("session_duration_min")).isEqualTo(30);
    }

    @Test
    void parseInflux_doesNotMultiplyClassCountsByFieldRows() {
        when(clinicalAlertRepository.findByPatientIdAndLastTriggeredAtGreaterThanEqualOrderByCreatedAtAsc(
                eq(patient.getId()), any(OffsetDateTime.class)))
                .thenReturn(List.of());

        StringBuilder csv = new StringBuilder("""
                #datatype,string,long,dateTime:RFC3339,string,string,double,string
                ,result,table,_time,_field,_value,predicted_class
                """);
        String[] classes = {"NORMAL", "ARRHYTHMIA", "ARRHYTHMIA"};
        String[] fields = {"hr_bpm", "sdnn", "rmssd", "sqi", "confidence", "inference_latency_ms"};
        for (int w = 0; w < classes.length; w++) {
            String ts = "2024-01-01T10:0%d:00Z".formatted(w);
            for (String field : fields) {
                double value = field.equals("hr_bpm") ? 70.0 + w : 1.0;
                csv.append(",_result,0,").append(ts).append(',').append(field)
                        .append(',').append(value).append(',').append(classes[w]).append('\n');
            }
        }

        when(restTemplate.postForEntity(any(String.class), any(HttpEntity.class), eq(String.class)))
                .thenReturn(new ResponseEntity<>(csv.toString(), HttpStatus.OK));

        Map<String, Object> metrics = aggregator(TestFixtures.propertiesWithInflux()).aggregate(patient, 30);

        assertThat(metrics.get("window_count")).isEqualTo(3);
        assertThat(((Number) metrics.get("arrhythmia_episode_count")).intValue()).isEqualTo(2);
        assertThat(((Number) metrics.get("noise_episode_count")).intValue()).isEqualTo(0);
        assertThat(metrics.get("dominant_class")).isEqualTo("ARRHYTHMIA");
    }

    @Test
    void aggregate_fallsBackWhenInfluxReturnsEmptyBody() {
        when(restTemplate.postForEntity(any(String.class), any(HttpEntity.class), eq(String.class)))
                .thenReturn(ResponseEntity.status(HttpStatus.OK).<String>build());
        when(clinicalAlertRepository.findByPatientIdAndLastTriggeredAtGreaterThanEqualOrderByCreatedAtAsc(
                eq(patient.getId()), any(OffsetDateTime.class)))
                .thenReturn(List.of());

        Map<String, Object> metrics = aggregator(TestFixtures.propertiesWithInflux()).aggregate(patient, 15);

        assertThat(metrics.get("metrics_source")).isEqualTo("clinical_alerts");
        assertThat(metrics.get("window_count")).isEqualTo(0);
    }

    @Test
    void aggregate_fallsBackWhenInfluxThrows() {
        when(restTemplate.postForEntity(any(String.class), any(HttpEntity.class), eq(String.class)))
                .thenThrow(new RestClientException("down"));
        when(clinicalAlertRepository.findByPatientIdAndLastTriggeredAtGreaterThanEqualOrderByCreatedAtAsc(
                eq(patient.getId()), any(OffsetDateTime.class)))
                .thenReturn(List.of());

        Map<String, Object> metrics = aggregator(TestFixtures.propertiesWithInflux()).aggregate(patient, 15);

        assertThat(metrics.get("metrics_source")).isEqualTo("clinical_alerts");
    }

    @Test
    void aggregate_fallsBackWhenInfluxCsvHasNoWindows() {
        when(restTemplate.postForEntity(any(String.class), any(HttpEntity.class), eq(String.class)))
                .thenReturn(new ResponseEntity<>("# only comment\n", HttpStatus.OK));
        when(clinicalAlertRepository.findByPatientIdAndLastTriggeredAtGreaterThanEqualOrderByCreatedAtAsc(
                eq(patient.getId()), any(OffsetDateTime.class)))
                .thenReturn(List.of());

        Map<String, Object> metrics = aggregator(TestFixtures.propertiesWithInflux()).aggregate(patient, 15);

        assertThat(metrics.get("metrics_source")).isEqualTo("clinical_alerts");
    }

    @Test
    void aggregate_fallsBackWhenInfluxUrlBlank() {
        CardioguardProperties props = TestFixtures.propertiesWithInflux("   ");
        when(clinicalAlertRepository.findByPatientIdAndLastTriggeredAtGreaterThanEqualOrderByCreatedAtAsc(
                eq(patient.getId()), any(OffsetDateTime.class)))
                .thenReturn(List.of());

        Map<String, Object> metrics = aggregator(props).aggregate(patient, 15);

        assertThat(metrics.get("metrics_source")).isEqualTo("clinical_alerts");
    }

    @Test
    void parseInflux_blankPredictedClassAndNoiseAndAfib_andNon2xx() {
        when(clinicalAlertRepository.findByPatientIdAndLastTriggeredAtGreaterThanEqualOrderByCreatedAtAsc(
                eq(patient.getId()), any(OffsetDateTime.class)))
                .thenReturn(List.of());

        String csv = """
                ,result,table,_time,_field,_value,predicted_class
                ,_result,0,2024-01-01T10:00:00Z,hr_bpm,70.0,
                ,_result,0,2024-01-01T10:01:00Z,hr_bpm,75.0,NOISE
                ,_result,0,2024-01-01T10:02:00Z,hr_bpm,80.0,AFIB
                ,_result,0,2024-01-01T10:03:00Z,hr_bpm,82.0,UNRELIABLE
                """;
        when(restTemplate.postForEntity(any(String.class), any(HttpEntity.class), eq(String.class)))
                .thenReturn(new ResponseEntity<>(csv, HttpStatus.OK));

        Map<String, Object> metrics = aggregator(TestFixtures.propertiesWithInflux()).aggregate(patient, 30);

        assertThat(metrics.get("window_count")).isEqualTo(4);
        assertThat(((Number) metrics.get("arrhythmia_episode_count")).intValue()).isEqualTo(1);
        assertThat(((Number) metrics.get("noise_episode_count")).intValue()).isEqualTo(2);
        assertThat(metrics.get("dominant_class")).isIn("UNKNOWN", "NOISE", "AFIB", "UNRELIABLE");

        when(restTemplate.postForEntity(any(String.class), any(HttpEntity.class), eq(String.class)))
                .thenReturn(new ResponseEntity<>("x", HttpStatus.BAD_GATEWAY));
        Map<String, Object> fallback = aggregator(TestFixtures.propertiesWithInflux()).aggregate(patient, 15);
        assertThat(fallback.get("metrics_source")).isEqualTo("clinical_alerts");
    }

    @Test
    void aggregate_fromAlerts_afibAndCriticalAndUnreliable() {
        ClinicalAlert a1 = TestFixtures.alert(UUID.randomUUID(), patient);
        a1.setHrBpm(90);
        a1.setDetectedClass("AFIB");
        ClinicalAlert a2 = TestFixtures.alert(UUID.randomUUID(), patient);
        a2.setHrBpm(95);
        a2.setDetectedClass("CRITICAL");
        ClinicalAlert a3 = TestFixtures.alert(UUID.randomUUID(), patient);
        a3.setHrBpm(100);
        a3.setDetectedClass("UNRELIABLE");

        when(clinicalAlertRepository.findByPatientIdAndLastTriggeredAtGreaterThanEqualOrderByCreatedAtAsc(
                eq(patient.getId()), any(OffsetDateTime.class)))
                .thenReturn(List.of(a1, a2, a3));

        Map<String, Object> metrics = aggregator(TestFixtures.properties()).aggregate(patient, 30);

        assertThat(((Number) metrics.get("arrhythmia_episode_count")).intValue()).isEqualTo(2);
        assertThat(((Number) metrics.get("noise_episode_count")).intValue()).isEqualTo(1);
        assertThat(metrics.get("dominant_class")).isIn("AFIB", "CRITICAL", "UNRELIABLE");
    }
}
