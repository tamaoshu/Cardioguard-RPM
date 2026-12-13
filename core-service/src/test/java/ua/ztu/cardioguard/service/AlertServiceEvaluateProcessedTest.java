package ua.ztu.cardioguard.service;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import java.util.Optional;
import java.util.UUID;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.mockito.ArgumentCaptor;
import ua.ztu.cardioguard.domain.ClinicalAlert;
import ua.ztu.cardioguard.domain.PatientProfile;
import ua.ztu.cardioguard.domain.Role;
import ua.ztu.cardioguard.domain.User;
import ua.ztu.cardioguard.dto.TelemetryDtos.ProcessedMessage;
import ua.ztu.cardioguard.dto.TelemetryDtos.RiskStatusPayload;
import ua.ztu.cardioguard.kafka.AlertEventProducer;
import ua.ztu.cardioguard.repository.ClinicalAlertRepository;
import ua.ztu.cardioguard.repository.PatientProfileRepository;
import ua.ztu.cardioguard.repository.UserRepository;
import ua.ztu.cardioguard.support.TestFixtures;
import ua.ztu.cardioguard.websocket.TelemetryWsService;

class AlertServiceEvaluateProcessedTest {

    private ClinicalAlertRepository clinicalAlertRepository;
    private PatientProfileRepository patientProfileRepository;
    private TelemetryWsService telemetryWsService;
    private AlertEventProducer alertEventProducer;
    private AlertService alertService;
    private PatientProfile patient;
    private UUID token;

    @BeforeEach
    void setUp() {
        clinicalAlertRepository = mock(ClinicalAlertRepository.class);
        patientProfileRepository = mock(PatientProfileRepository.class);
        UserRepository userRepository = mock(UserRepository.class);
        PatientService patientService = mock(PatientService.class);
        telemetryWsService = mock(TelemetryWsService.class);
        alertEventProducer = mock(AlertEventProducer.class);
        alertService = new AlertService(
                clinicalAlertRepository,
                patientProfileRepository,
                userRepository,
                patientService,
                telemetryWsService,
                alertEventProducer,
                TestFixtures.properties()
        );

        User doctor = TestFixtures.user(UUID.randomUUID(), "doc@test.local", Role.ROLE_DOCTOR);
        token = UUID.randomUUID();
        patient = TestFixtures.patient(UUID.randomUUID(), doctor, token, 0.70);
        when(patientProfileRepository.findByTelemetryToken(token)).thenReturn(Optional.of(patient));
        when(clinicalAlertRepository.save(any(ClinicalAlert.class))).thenAnswer(inv -> {
            ClinicalAlert alert = inv.getArgument(0);
            if (alert.getId() == null) {
                alert.setId(UUID.randomUUID());
            }
            return alert;
        });
    }

    @Test
    void skipsWhenWindowNotReady() {
        ProcessedMessage message = TestFixtures.processed(token, false, 0.9, false, 0.9, "ARRHYTHMIA");
        alertService.evaluateProcessed(message);
        verify(telemetryWsService, never()).publishRisk(any());
        verify(clinicalAlertRepository, never()).save(any());
    }

    @Test
    void skipsUnknownTelemetryToken() {
        UUID unknown = UUID.randomUUID();
        when(patientProfileRepository.findByTelemetryToken(unknown)).thenReturn(Optional.empty());
        alertService.evaluateProcessed(
                TestFixtures.processed(unknown, true, 0.9, false, 0.9, "ARRHYTHMIA"));
        verify(telemetryWsService, never()).publishRisk(any());
    }

    @Test
    void classifiesUnreliable_whenSqiLow() {
        alertService.evaluateProcessed(
                TestFixtures.processed(token, true, 0.20, false, 0.90, "ARRHYTHMIA"));
        assertRisk("UNRELIABLE");
        verify(clinicalAlertRepository, never()).save(any());
    }

    @Test
    void classifiesUnreliable_whenAlertBlocked() {
        alertService.evaluateProcessed(
                TestFixtures.processed(token, true, 0.90, true, 0.90, "ARRHYTHMIA"));
        assertRisk("UNRELIABLE");
        verify(clinicalAlertRepository, never()).save(any());
    }

    @Test
    void classifiesNormal_belowPreAlertFloor() {
        alertService.evaluateProcessed(
                TestFixtures.processed(token, true, 0.90, false, 0.20, "NORMAL"));
        assertRisk("NORMAL");
        verify(clinicalAlertRepository, never()).save(any());
    }

    @Test
    void classifiesPreAlert_betweenFloorAndThreshold() {
        alertService.evaluateProcessed(
                TestFixtures.processed(token, true, 0.90, false, 0.50, "ARRHYTHMIA"));
        assertRisk("PRE_ALERT");
        verify(clinicalAlertRepository, never()).save(any());
    }

    @Test
    void criticalRequiresTwoConsecutiveWindows() {
        ProcessedMessage critical = TestFixtures.processed(
                token, true, 0.90, false, 0.85, "ARRHYTHMIA");

        alertService.evaluateProcessed(critical);
        verify(clinicalAlertRepository, never()).save(any());

        alertService.evaluateProcessed(critical);
        verify(clinicalAlertRepository, times(1)).save(any(ClinicalAlert.class));
        verify(alertEventProducer, times(1)).publish(any(ClinicalAlert.class), eq(token));
        verify(telemetryWsService, times(1)).publishAlert(any(), eq(token));
    }

    @Test
    void nonCriticalResetsConsecutiveCounter() {
        ProcessedMessage critical = TestFixtures.processed(
                token, true, 0.90, false, 0.85, "ARRHYTHMIA");
        ProcessedMessage normal = TestFixtures.processed(
                token, true, 0.90, false, 0.10, "NORMAL");

        alertService.evaluateProcessed(critical);
        alertService.evaluateProcessed(normal);
        alertService.evaluateProcessed(critical);

        verify(clinicalAlertRepository, never()).save(any());
    }

    @Test
    void resetConsecutiveCritical_allowsFreshStreak() {
        ProcessedMessage critical = TestFixtures.processed(
                token, true, 0.90, false, 0.85, "ARRHYTHMIA");
        alertService.evaluateProcessed(critical);
        alertService.resetConsecutiveCritical(token);
        alertService.evaluateProcessed(critical);
        verify(clinicalAlertRepository, never()).save(any());
        alertService.evaluateProcessed(critical);
        verify(clinicalAlertRepository, times(1)).save(any());
    }

    @Test
    void persistedAlertUsesPredictedClassAndProbabilities() {
        AtomicReference<ClinicalAlert> saved = new AtomicReference<>();
        when(clinicalAlertRepository.save(any(ClinicalAlert.class))).thenAnswer(inv -> {
            ClinicalAlert alert = inv.getArgument(0);
            alert.setId(UUID.randomUUID());
            saved.set(alert);
            return alert;
        });

        ProcessedMessage critical = TestFixtures.processed(
                token, true, 0.88, false, 0.92, "AFIB");
        alertService.evaluateProcessed(critical);
        alertService.evaluateProcessed(critical);

        assertThat(saved.get().getDetectedClass()).isEqualTo("AFIB");
        assertThat(saved.get().getConfidence()).isEqualTo(0.92);
        assertThat(saved.get().getPatient()).isSameAs(patient);
        assertThat(saved.get().isAcknowledged()).isFalse();
    }

    @Test
    void thetaBelowFloor_pBetweenThetaAndFloor_isNormal() {
        patient.setAlertThreshold(0.20);
        alertService.evaluateProcessed(
                TestFixtures.processed(token, true, 0.90, false, 0.25, "ARRHYTHMIA"));
        assertRisk("NORMAL");
        verify(clinicalAlertRepository, never()).save(any());
    }

    @Test
    void thetaBelowFloor_pAboveFloor_isCritical() {
        patient.setAlertThreshold(0.20);
        ProcessedMessage critical = TestFixtures.processed(
                token, true, 0.90, false, 0.40, "ARRHYTHMIA");
        alertService.evaluateProcessed(critical);
        ArgumentCaptor<RiskStatusPayload> captor = ArgumentCaptor.forClass(RiskStatusPayload.class);
        verify(telemetryWsService).publishRisk(captor.capture());
        assertThat(captor.getValue().riskStatus()).isEqualTo("CRITICAL");
        alertService.evaluateProcessed(critical);
        verify(clinicalAlertRepository, times(1)).save(any(ClinicalAlert.class));
    }

    @Test
    void pEqualsThetaAtFloor_isCritical() {
        patient.setAlertThreshold(0.35);
        alertService.evaluateProcessed(
                TestFixtures.processed(token, true, 0.90, false, 0.35, "ARRHYTHMIA"));
        assertRisk("CRITICAL");
    }

    @Test
    void pEqualsTheta_isCritical() {
        alertService.evaluateProcessed(
                TestFixtures.processed(token, true, 0.90, false, 0.70, "ARRHYTHMIA"));
        assertRisk("CRITICAL");
    }

    @Test
    void predictedNoise_neverPersistsCriticalAlert() {
        ProcessedMessage noise = TestFixtures.processed(
                token, true, 0.90, false, 0.95, "NOISE");
        alertService.evaluateProcessed(noise);
        assertRisk("PRE_ALERT");
        alertService.evaluateProcessed(noise);
        verify(clinicalAlertRepository, never()).save(any());
    }

    @Test
    void seriesBreak_betweenCriticalWindows_resetsCounter() {
        ProcessedMessage critical = TestFixtures.processed(
                token, true, 0.90, false, 0.85, "ARRHYTHMIA");
        ProcessedMessage preAlert = TestFixtures.processed(
                token, true, 0.90, false, 0.50, "ARRHYTHMIA");

        alertService.evaluateProcessed(critical);
        alertService.evaluateProcessed(preAlert);
        alertService.evaluateProcessed(critical);

        verify(clinicalAlertRepository, never()).save(any());
    }

    private void assertRisk(String expected) {
        ArgumentCaptor<RiskStatusPayload> captor = ArgumentCaptor.forClass(RiskStatusPayload.class);
        verify(telemetryWsService).publishRisk(captor.capture());
        assertThat(captor.getValue().riskStatus()).isEqualTo(expected);
        assertThat(captor.getValue().telemetryToken()).isEqualTo(token);
    }
}
