package ua.ztu.cardioguard.service;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyDouble;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import java.time.Clock;
import java.time.Duration;
import java.time.Instant;
import java.time.OffsetDateTime;
import java.time.ZoneId;
import java.time.ZoneOffset;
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
import ua.ztu.cardioguard.dto.AlertDtos.AlertResponse;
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
    private MutableClock clock;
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
        clock = new MutableClock(Instant.now());
        alertService = new AlertService(
                clinicalAlertRepository,
                patientProfileRepository,
                userRepository,
                patientService,
                telemetryWsService,
                alertEventProducer,
                TestFixtures.properties(),
                clock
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

    @Test
    void triggerWithin60s_updatesExistingEventWithoutPublishingKafka() {
        long t0 = 1_700_000_000_000L;
        long t1 = t0 + 60_000L; // exact 60s boundary -> merge
        clock.setInstant(Instant.ofEpochMilli(t1));
        ClinicalAlert existing = TestFixtures.alert(UUID.randomUUID(), patient);
        OffsetDateTime ts0 = Instant.ofEpochMilli(t0).atOffset(ZoneOffset.UTC);
        existing.setCreatedAt(ts0);
        existing.setLastTriggeredAt(ts0);
        existing.setTriggerCount(1);
        existing.setMaxConfidence(0.85);
        existing.setAcknowledged(true);

        when(clinicalAlertRepository.findTopByPatientIdOrderByLastTriggeredAtDesc(patient.getId()))
                .thenReturn(Optional.of(existing));
        when(clinicalAlertRepository.findById(existing.getId())).thenReturn(Optional.of(existing));
        when(clinicalAlertRepository.recordRepeatTrigger(
                eq(existing.getId()), any(), anyDouble(), anyDouble(), anyDouble(), anyDouble(), anyDouble(), anyString()))
                .thenReturn(1);

        ProcessedMessage msg = TestFixtures.processedAt(
                token, t1, true, 0.90, false, 0.94, "ARRHYTHMIA");
        alertService.evaluateProcessed(msg);
        alertService.evaluateProcessed(msg);

        verify(clinicalAlertRepository, never()).save(any());
        verify(clinicalAlertRepository, times(1)).recordRepeatTrigger(
                eq(existing.getId()),
                eq(Instant.ofEpochMilli(t1).atOffset(ZoneOffset.UTC)),
                eq(0.94),
                anyDouble(),
                anyDouble(),
                anyDouble(),
                anyDouble(),
                eq("ARRHYTHMIA"));
        verify(alertEventProducer, never()).publish(any(), any());
        ArgumentCaptor<AlertResponse> wsCaptor = ArgumentCaptor.forClass(AlertResponse.class);
        verify(telemetryWsService, times(1)).publishAlert(wsCaptor.capture(), eq(token));
        assertThat(wsCaptor.getValue().id()).isEqualTo(existing.getId());
    }

    @Test
    void triggerAfter60s_createsNewUnacknowledgedEventEvenIfPreviousAcked() {
        long t0 = 1_700_000_000_000L;
        long t1 = t0 + 61_000L; // > 60s -> new event
        clock.setInstant(Instant.ofEpochMilli(t1));
        ClinicalAlert existing = TestFixtures.alert(UUID.randomUUID(), patient);
        OffsetDateTime ts0 = Instant.ofEpochMilli(t0).atOffset(ZoneOffset.UTC);
        existing.setCreatedAt(ts0);
        existing.setLastTriggeredAt(ts0);
        existing.setAcknowledged(true);

        when(clinicalAlertRepository.findTopByPatientIdOrderByLastTriggeredAtDesc(patient.getId()))
                .thenReturn(Optional.of(existing));

        ProcessedMessage msg = TestFixtures.processedAt(
                token, t1, true, 0.90, false, 0.88, "ARRHYTHMIA");
        alertService.evaluateProcessed(msg);
        alertService.evaluateProcessed(msg);

        ArgumentCaptor<ClinicalAlert> savedCaptor = ArgumentCaptor.forClass(ClinicalAlert.class);
        verify(clinicalAlertRepository, times(1)).save(savedCaptor.capture());
        assertThat(savedCaptor.getValue().isAcknowledged()).isFalse();
        assertThat(savedCaptor.getValue().getTriggerCount()).isEqualTo(1);
        assertThat(savedCaptor.getValue().getCreatedAt())
                .isEqualTo(Instant.ofEpochMilli(t1).atOffset(ZoneOffset.UTC));
        assertThat(savedCaptor.getValue().getLastTriggeredAt())
                .isEqualTo(Instant.ofEpochMilli(t1).atOffset(ZoneOffset.UTC));
        verify(alertEventProducer, times(1)).publish(any(), eq(token));
        verify(telemetryWsService, times(1)).publishAlert(any(), eq(token));
    }

    @Test
    void freshServiceInstance_mergesWithLatestDbEventAcrossRestart() {
        long t0 = 1_700_000_000_000L;
        long t1 = t0 + 25_000L;
        clock.setInstant(Instant.ofEpochMilli(t1));
        ClinicalAlert dbAlert = TestFixtures.alert(UUID.randomUUID(), patient);
        OffsetDateTime ts0 = Instant.ofEpochMilli(t0).atOffset(ZoneOffset.UTC);
        dbAlert.setCreatedAt(ts0);
        dbAlert.setLastTriggeredAt(ts0);

        when(clinicalAlertRepository.findTopByPatientIdOrderByLastTriggeredAtDesc(patient.getId()))
                .thenReturn(Optional.of(dbAlert));
        when(clinicalAlertRepository.findById(dbAlert.getId())).thenReturn(Optional.of(dbAlert));

        AlertService restarted = new AlertService(
                clinicalAlertRepository,
                patientProfileRepository,
                mock(UserRepository.class),
                mock(PatientService.class),
                telemetryWsService,
                alertEventProducer,
                TestFixtures.properties(),
                clock
        );
        ProcessedMessage msg = TestFixtures.processedAt(
                token, t1, true, 0.90, false, 0.82, "ARRHYTHMIA");
        restarted.evaluateProcessed(msg);
        restarted.evaluateProcessed(msg);

        verify(clinicalAlertRepository, times(1)).recordRepeatTrigger(
                eq(dbAlert.getId()), any(), eq(0.82), anyDouble(), anyDouble(), anyDouble(), anyDouble(), eq("ARRHYTHMIA"));
        verify(clinicalAlertRepository, never()).save(any());
        verify(alertEventProducer, never()).publish(any(), any());
    }

    @Test
    void minorBackwardJitterWithinWindow_mergesIntoExistingEvent() {
        long t0 = 1_700_000_000_000L;
        long tBehindSmall = t0 - 5_000L;
        clock.setInstant(Instant.ofEpochMilli(t0));
        ClinicalAlert existing = TestFixtures.alert(UUID.randomUUID(), patient);
        OffsetDateTime ts0 = Instant.ofEpochMilli(t0).atOffset(ZoneOffset.UTC);
        existing.setCreatedAt(ts0);
        existing.setLastTriggeredAt(ts0);
        existing.setTriggerCount(2);

        when(clinicalAlertRepository.findTopByPatientIdOrderByLastTriggeredAtDesc(patient.getId()))
                .thenReturn(Optional.of(existing));
        when(clinicalAlertRepository.findById(existing.getId())).thenReturn(Optional.of(existing));

        ProcessedMessage small = TestFixtures.processedAt(
                token, tBehindSmall, true, 0.90, false, 0.86, "ARRHYTHMIA");
        alertService.evaluateProcessed(small);
        alertService.evaluateProcessed(small);

        verify(clinicalAlertRepository, times(1)).recordRepeatTrigger(
                eq(existing.getId()), any(), eq(0.86), anyDouble(), anyDouble(), anyDouble(), anyDouble(), eq("ARRHYTHMIA"));
        verify(clinicalAlertRepository, never()).save(any());
        verify(alertEventProducer, never()).publish(any(), any());
        verify(telemetryWsService, times(1)).publishAlert(any(), eq(token));
    }

    @Test
    void laggingSensorClockBy3Hours_createsSingleNewUnackedEventAndMergesRepeat() {
        Instant serverNow = Instant.ofEpochMilli(1_700_000_000_000L);
        clock.setInstant(serverNow);
        OffsetDateTime serverTime = serverNow.atOffset(ZoneOffset.UTC);

        ClinicalAlert oldAcked = TestFixtures.alert(UUID.randomUUID(), patient);
        oldAcked.setCreatedAt(serverTime.minusMinutes(12));
        oldAcked.setLastTriggeredAt(serverTime.minusMinutes(10));
        oldAcked.setAcknowledged(true);
        oldAcked.setTriggerCount(1);

        AtomicReference<ClinicalAlert> latest = new AtomicReference<>(oldAcked);
        when(clinicalAlertRepository.findTopByPatientIdOrderByLastTriggeredAtDesc(patient.getId()))
                .thenAnswer(inv -> Optional.ofNullable(latest.get()));
        when(clinicalAlertRepository.save(any(ClinicalAlert.class))).thenAnswer(inv -> {
            ClinicalAlert alert = inv.getArgument(0);
            alert.setId(UUID.randomUUID());
            latest.set(alert);
            return alert;
        });
        when(clinicalAlertRepository.findById(any(UUID.class)))
                .thenAnswer(inv -> Optional.ofNullable(latest.get())
                        .filter(a -> a.getId().equals(inv.getArgument(0))));

        long skewedMs1 = serverNow.minus(Duration.ofHours(3)).toEpochMilli();
        ProcessedMessage msg1 = TestFixtures.processedAt(
                token, skewedMs1, true, 0.90, false, 0.87, "ARRHYTHMIA");
        alertService.evaluateProcessed(msg1);
        alertService.evaluateProcessed(msg1);

        ClinicalAlert created = latest.get();
        assertThat(created.getId()).isNotEqualTo(oldAcked.getId());
        assertThat(created.isAcknowledged()).isFalse();
        assertThat(created.getCreatedAt()).isEqualTo(serverTime);
        assertThat(created.getLastTriggeredAt()).isEqualTo(serverTime);
        verify(clinicalAlertRepository, times(1)).save(any(ClinicalAlert.class));
        verify(alertEventProducer, times(1)).publish(created, token);

        clock.advanceSeconds(2);
        long skewedMs2 = skewedMs1 + 2_000L;
        ProcessedMessage msg2 = TestFixtures.processedAt(
                token, skewedMs2, true, 0.91, false, 0.92, "ARRHYTHMIA");
        alertService.evaluateProcessed(msg2);
        alertService.evaluateProcessed(msg2);

        verify(clinicalAlertRepository, times(1)).save(any(ClinicalAlert.class));
        verify(clinicalAlertRepository, times(1)).recordRepeatTrigger(
                eq(created.getId()),
                eq(serverTime.plusSeconds(2)),
                eq(0.92),
                anyDouble(),
                anyDouble(),
                anyDouble(),
                anyDouble(),
                eq("ARRHYTHMIA"));
        verify(alertEventProducer, times(1)).publish(any(), eq(token));
    }

    @Test
    void fastSensorClockBy3Hours_createsSingleNewUnackedEventAndMergesRepeat() {
        Instant serverNow = Instant.ofEpochMilli(1_700_000_000_000L);
        clock.setInstant(serverNow);
        OffsetDateTime serverTime = serverNow.atOffset(ZoneOffset.UTC);

        ClinicalAlert oldAcked = TestFixtures.alert(UUID.randomUUID(), patient);
        oldAcked.setCreatedAt(serverTime.minusMinutes(12));
        oldAcked.setLastTriggeredAt(serverTime.minusMinutes(10));
        oldAcked.setAcknowledged(true);
        oldAcked.setTriggerCount(1);

        AtomicReference<ClinicalAlert> latest = new AtomicReference<>(oldAcked);
        when(clinicalAlertRepository.findTopByPatientIdOrderByLastTriggeredAtDesc(patient.getId()))
                .thenAnswer(inv -> Optional.ofNullable(latest.get()));
        when(clinicalAlertRepository.save(any(ClinicalAlert.class))).thenAnswer(inv -> {
            ClinicalAlert alert = inv.getArgument(0);
            alert.setId(UUID.randomUUID());
            latest.set(alert);
            return alert;
        });
        when(clinicalAlertRepository.findById(any(UUID.class)))
                .thenAnswer(inv -> Optional.ofNullable(latest.get())
                        .filter(a -> a.getId().equals(inv.getArgument(0))));

        long skewedMs1 = serverNow.plus(Duration.ofHours(3)).toEpochMilli();
        ProcessedMessage msg1 = TestFixtures.processedAt(
                token, skewedMs1, true, 0.90, false, 0.84, "ARRHYTHMIA");
        alertService.evaluateProcessed(msg1);
        alertService.evaluateProcessed(msg1);

        ClinicalAlert created = latest.get();
        assertThat(created.getId()).isNotEqualTo(oldAcked.getId());
        assertThat(created.isAcknowledged()).isFalse();
        assertThat(created.getCreatedAt()).isEqualTo(serverTime);
        assertThat(created.getLastTriggeredAt()).isEqualTo(serverTime);
        verify(clinicalAlertRepository, times(1)).save(any(ClinicalAlert.class));
        verify(alertEventProducer, times(1)).publish(created, token);

        clock.advanceSeconds(2);
        long skewedMs2 = skewedMs1 + 2_000L;
        ProcessedMessage msg2 = TestFixtures.processedAt(
                token, skewedMs2, true, 0.92, false, 0.90, "ARRHYTHMIA");
        alertService.evaluateProcessed(msg2);
        alertService.evaluateProcessed(msg2);

        verify(clinicalAlertRepository, times(1)).save(any(ClinicalAlert.class));
        verify(clinicalAlertRepository, times(1)).recordRepeatTrigger(
                eq(created.getId()),
                eq(serverTime.plusSeconds(2)),
                eq(0.90),
                anyDouble(),
                anyDouble(),
                anyDouble(),
                anyDouble(),
                eq("ARRHYTHMIA"));
        verify(alertEventProducer, times(1)).publish(any(), eq(token));
    }

    @Test
    void nonPositiveTimestamp_usesServerTimeAndLargeNegativeGapDoesNotMerge() {
        Instant serverNow = Instant.ofEpochMilli(1_700_000_000_000L);
        clock.setInstant(serverNow);
        OffsetDateTime serverTime = serverNow.atOffset(ZoneOffset.UTC);

        ClinicalAlert futureAlert = TestFixtures.alert(UUID.randomUUID(), patient);
        futureAlert.setCreatedAt(serverTime.plusMinutes(5));
        futureAlert.setLastTriggeredAt(serverTime.plusMinutes(5));

        when(clinicalAlertRepository.findTopByPatientIdOrderByLastTriggeredAtDesc(patient.getId()))
                .thenReturn(Optional.of(futureAlert));

        ProcessedMessage msg = TestFixtures.processedAt(
                token, 0L, true, 0.90, false, 0.88, "ARRHYTHMIA");
        alertService.evaluateProcessed(msg);
        alertService.evaluateProcessed(msg);

        ArgumentCaptor<ClinicalAlert> savedCaptor = ArgumentCaptor.forClass(ClinicalAlert.class);
        verify(clinicalAlertRepository, times(1)).save(savedCaptor.capture());
        assertThat(savedCaptor.getValue().getCreatedAt()).isEqualTo(serverTime);
        assertThat(savedCaptor.getValue().isAcknowledged()).isFalse();
        verify(clinicalAlertRepository, never()).recordRepeatTrigger(
                any(), any(), anyDouble(), anyDouble(), anyDouble(), anyDouble(), anyDouble(), anyString());
    }

    private void assertRisk(String expected) {
        ArgumentCaptor<RiskStatusPayload> captor = ArgumentCaptor.forClass(RiskStatusPayload.class);
        verify(telemetryWsService).publishRisk(captor.capture());
        assertThat(captor.getValue().riskStatus()).isEqualTo(expected);
        assertThat(captor.getValue().telemetryToken()).isEqualTo(token);
    }

    private static final class MutableClock extends Clock {
        private Instant instant;

        private MutableClock(Instant initial) {
            this.instant = initial;
        }

        void setInstant(Instant instant) {
            this.instant = instant;
        }

        void advanceSeconds(long seconds) {
            this.instant = this.instant.plusSeconds(seconds);
        }

        @Override
        public ZoneId getZone() {
            return ZoneOffset.UTC;
        }

        @Override
        public Clock withZone(ZoneId zone) {
            return this;
        }

        @Override
        public Instant instant() {
            return instant;
        }
    }
}
