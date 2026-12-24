package ua.ztu.cardioguard.api;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import java.time.Instant;
import java.time.OffsetDateTime;
import java.time.ZoneOffset;
import java.util.UUID;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import ua.ztu.cardioguard.domain.ClinicalAlert;
import ua.ztu.cardioguard.domain.PatientProfile;
import ua.ztu.cardioguard.domain.User;
import ua.ztu.cardioguard.service.AlertService;
import ua.ztu.cardioguard.service.SessionMetricsAggregator;
import ua.ztu.cardioguard.support.AbstractIntegrationTest;
import ua.ztu.cardioguard.support.TestFixtures;

class AlertApiIT extends AbstractIntegrationTest {

    @Autowired
    private AlertService alertService;

    @Autowired
    private SessionMetricsAggregator sessionMetricsAggregator;

    @Test
    void listAndAcknowledgeAlert() throws Exception {
        User doctor = persistDoctor("alerts@test.local", "Doctor123!");
        PatientProfile patient = persistPatient(doctor, "Alert Patient", UUID.randomUUID());

        OffsetDateTime now = OffsetDateTime.now(ZoneOffset.UTC);
        ClinicalAlert alert = new ClinicalAlert();
        alert.setPatient(patient);
        alert.setDetectedClass("ARRHYTHMIA");
        alert.setConfidence(0.91);
        alert.setMaxConfidence(0.91);
        alert.setHrBpm(130);
        alert.setSdnnMs(35);
        alert.setRmssdMs(22);
        alert.setSqiScore(0.82);
        alert.setAcknowledged(false);
        alert.setCreatedAt(now);
        alert.setLastTriggeredAt(now);
        alert.setTriggerCount(1);
        alert = clinicalAlertRepository.save(alert);

        mockMvc.perform(get("/api/patients/" + patient.getId() + "/alerts")
                        .header("Authorization", bearer(doctor)))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$[0].id").value(alert.getId().toString()))
                .andExpect(jsonPath("$[0].acknowledged").value(false))
                .andExpect(jsonPath("$[0].triggerCount").value(1))
                .andExpect(jsonPath("$[0].maxConfidence").value(0.91));

        mockMvc.perform(post("/api/patients/" + patient.getId() + "/alerts/"
                        + alert.getId() + "/ack")
                        .header("Authorization", bearer(doctor)))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.acknowledged").value(true));
    }

    @Test
    void repeatTriggerWithin60sPreservesAck_andAfter60sCreatesNewUnackedEvent() throws Exception {
        User doctor = persistDoctor("events@test.local", "Doctor123!");
        UUID token = UUID.randomUUID();
        PatientProfile patient = persistPatient(doctor, "Event Patient", token);

        long nowMs = System.currentTimeMillis();
        long t0 = nowMs - 40_000L;
        var m0 = TestFixtures.processedAt(token, t0, true, 0.90, false, 0.80, "ARRHYTHMIA");
        alertService.evaluateProcessed(m0);
        alertService.evaluateProcessed(m0);

        var first = clinicalAlertRepository.findByPatientIdOrderByCreatedAtDesc(patient.getId()).getFirst();
        assertThat(first.getTriggerCount()).isEqualTo(1);
        assertThat(first.isAcknowledged()).isFalse();

        // Doctor acknowledges the event.
        mockMvc.perform(post("/api/patients/" + patient.getId() + "/alerts/"
                        + first.getId() + "/ack")
                        .header("Authorization", bearer(doctor)))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.acknowledged").value(true));

        // Repeat trigger 30s later (also simulates restart via resetConsecutiveCritical).
        alertService.resetConsecutiveCritical(token);
        long t1 = t0 + 30_000L;
        var m1 = TestFixtures.processedAt(token, t1, true, 0.92, false, 0.93, "ARRHYTHMIA");
        alertService.evaluateProcessed(m1);
        alertService.evaluateProcessed(m1);

        var afterMerge = clinicalAlertRepository.findByPatientIdOrderByCreatedAtDesc(patient.getId());
        assertThat(afterMerge).hasSize(1);
        assertThat(afterMerge.getFirst().getId()).isEqualTo(first.getId());
        assertThat(afterMerge.getFirst().getTriggerCount()).isEqualTo(2);
        assertThat(afterMerge.getFirst().getMaxConfidence()).isEqualTo(0.93);
        assertThat(afterMerge.getFirst().getLastTriggeredAt())
                .isEqualTo(Instant.ofEpochMilli(t1).atOffset(ZoneOffset.UTC));
        assertThat(afterMerge.getFirst().isAcknowledged()).isTrue();
        assertThat(afterMerge.getFirst().getAcknowledgedBy()).isNotNull();

        // Trigger 61s after last_triggered_at -> NEW unacknowledged event.
        long t2 = t1 + 61_000L;
        var m2 = TestFixtures.processedAt(token, t2, true, 0.88, false, 0.86, "ARRHYTHMIA");
        alertService.evaluateProcessed(m2);
        alertService.evaluateProcessed(m2);

        var afterGap = clinicalAlertRepository.findByPatientIdOrderByCreatedAtDesc(patient.getId());
        assertThat(afterGap).hasSize(2);
        assertThat(afterGap.getFirst().getId()).isNotEqualTo(first.getId());
        assertThat(afterGap.getFirst().isAcknowledged()).isFalse();
        assertThat(afterGap.getFirst().getTriggerCount()).isEqualTo(1);
        assertThat(afterGap.getFirst().getCreatedAt())
                .isEqualTo(Instant.ofEpochMilli(t2).atOffset(ZoneOffset.UTC));
    }

    @Test
    void sessionMetricsAggregator_includesOngoingEventByLastTriggeredAt() {
        User doctor = persistDoctor("ongoing@test.local", "Doctor123!");
        PatientProfile patient = persistPatient(doctor, "Ongoing Patient", UUID.randomUUID());

        OffsetDateTime now = OffsetDateTime.now(ZoneOffset.UTC);
        ClinicalAlert ongoing = new ClinicalAlert();
        ongoing.setPatient(patient);
        ongoing.setDetectedClass("ARRHYTHMIA");
        ongoing.setConfidence(0.88);
        ongoing.setMaxConfidence(0.92);
        ongoing.setHrBpm(118);
        ongoing.setSdnnMs(45);
        ongoing.setRmssdMs(32);
        ongoing.setSqiScore(0.90);
        ongoing.setAcknowledged(false);
        ongoing.setCreatedAt(now.minusHours(2));
        ongoing.setLastTriggeredAt(now.minusSeconds(10));
        ongoing.setTriggerCount(4);
        clinicalAlertRepository.save(ongoing);

        ClinicalAlert old = new ClinicalAlert();
        old.setPatient(patient);
        old.setDetectedClass("ARRHYTHMIA");
        old.setConfidence(0.82);
        old.setMaxConfidence(0.82);
        old.setHrBpm(110);
        old.setSdnnMs(40);
        old.setRmssdMs(30);
        old.setSqiScore(0.88);
        old.setAcknowledged(false);
        old.setCreatedAt(now.minusHours(2));
        old.setLastTriggeredAt(now.minusMinutes(45));
        old.setTriggerCount(2);
        clinicalAlertRepository.save(old);

        var metrics = sessionMetricsAggregator.aggregate(patient, 30);
        assertThat(metrics.get("persisted_alert_count")).isEqualTo(1);
        assertThat(metrics.get("persisted_alert_trigger_count")).isEqualTo(4);
    }

    @Test
    void backwardClockShift_mergesAndKeepsLastTriggeredAtMonotonic() {
        User doctor = persistDoctor("skew@test.local", "Doctor123!");
        UUID token = UUID.randomUUID();
        PatientProfile patient = persistPatient(doctor, "Clock Skew Patient", token);

        long t0 = System.currentTimeMillis();
        var m0 = TestFixtures.processedAt(token, t0, true, 0.90, false, 0.80, "ARRHYTHMIA");
        alertService.evaluateProcessed(m0);
        alertService.evaluateProcessed(m0);

        var back1 = TestFixtures.processedAt(token, t0 - 10_000L, true, 0.90, false, 0.85, "ARRHYTHMIA");
        alertService.evaluateProcessed(back1);
        alertService.evaluateProcessed(back1);

        var back2 = TestFixtures.processedAt(token, t0 - 5_000L, true, 0.90, false, 0.91, "ARRHYTHMIA");
        alertService.evaluateProcessed(back2);
        alertService.evaluateProcessed(back2);

        var rows = clinicalAlertRepository.findByPatientIdOrderByCreatedAtDesc(patient.getId());
        assertThat(rows).hasSize(1);
        assertThat(rows.getFirst().getTriggerCount()).isEqualTo(3);
        assertThat(rows.getFirst().getMaxConfidence()).isEqualTo(0.91);
        assertThat(rows.getFirst().getLastTriggeredAt())
                .isEqualTo(Instant.ofEpochMilli(t0).atOffset(ZoneOffset.UTC));
    }

    @Test
    void laggingSensorClockBy3Hours_afterAckedEvent10MinAgo_createsSingleNewUnackedEvent() {
        User doctor = persistDoctor("lag3h@test.local", "Doctor123!");
        UUID token = UUID.randomUUID();
        PatientProfile patient = persistPatient(doctor, "Lagging Clock Patient", token);

        OffsetDateTime now = OffsetDateTime.now(ZoneOffset.UTC);
        ClinicalAlert oldAcked = new ClinicalAlert();
        oldAcked.setPatient(patient);
        oldAcked.setDetectedClass("ARRHYTHMIA");
        oldAcked.setConfidence(0.82);
        oldAcked.setMaxConfidence(0.82);
        oldAcked.setHrBpm(112);
        oldAcked.setSdnnMs(40);
        oldAcked.setRmssdMs(28);
        oldAcked.setSqiScore(0.90);
        oldAcked.setAcknowledged(true);
        oldAcked.setAcknowledgedBy(doctor);
        oldAcked.setCreatedAt(now.minusMinutes(12));
        oldAcked.setLastTriggeredAt(now.minusMinutes(10));
        oldAcked.setTriggerCount(1);
        oldAcked = clinicalAlertRepository.save(oldAcked);

        long lagMs = now.minusHours(3).toInstant().toEpochMilli();
        var m1 = TestFixtures.processedAt(token, lagMs, true, 0.90, false, 0.85, "ARRHYTHMIA");
        alertService.evaluateProcessed(m1);
        alertService.evaluateProcessed(m1);

        var m2 = TestFixtures.processedAt(token, lagMs + 2_000L, true, 0.91, false, 0.92, "ARRHYTHMIA");
        alertService.evaluateProcessed(m2);
        alertService.evaluateProcessed(m2);

        var rows = clinicalAlertRepository.findByPatientIdOrderByCreatedAtDesc(patient.getId());
        assertThat(rows).hasSize(2);
        ClinicalAlert newest = rows.getFirst();
        ClinicalAlert previous = rows.getLast();
        assertThat(newest.getId()).isNotEqualTo(oldAcked.getId());
        assertThat(newest.isAcknowledged()).isFalse();
        assertThat(newest.getTriggerCount()).isEqualTo(2);
        assertThat(newest.getMaxConfidence()).isEqualTo(0.92);
        assertThat(newest.getCreatedAt()).isBetween(now.minusSeconds(10), now.plusSeconds(10));
        assertThat(previous.getId()).isEqualTo(oldAcked.getId());
        assertThat(previous.isAcknowledged()).isTrue();
        assertThat(previous.getTriggerCount()).isEqualTo(1);
    }

    @Test
    void fastSensorClockBy3Hours_afterAckedEvent10MinAgo_createsSingleNewUnackedEvent() {
        User doctor = persistDoctor("fast3h@test.local", "Doctor123!");
        UUID token = UUID.randomUUID();
        PatientProfile patient = persistPatient(doctor, "Fast Clock Patient", token);

        OffsetDateTime now = OffsetDateTime.now(ZoneOffset.UTC);
        ClinicalAlert oldAcked = new ClinicalAlert();
        oldAcked.setPatient(patient);
        oldAcked.setDetectedClass("ARRHYTHMIA");
        oldAcked.setConfidence(0.81);
        oldAcked.setMaxConfidence(0.81);
        oldAcked.setHrBpm(115);
        oldAcked.setSdnnMs(42);
        oldAcked.setRmssdMs(30);
        oldAcked.setSqiScore(0.89);
        oldAcked.setAcknowledged(true);
        oldAcked.setAcknowledgedBy(doctor);
        oldAcked.setCreatedAt(now.minusMinutes(12));
        oldAcked.setLastTriggeredAt(now.minusMinutes(10));
        oldAcked.setTriggerCount(1);
        oldAcked = clinicalAlertRepository.save(oldAcked);

        long fastMs = now.plusHours(3).toInstant().toEpochMilli();
        var m1 = TestFixtures.processedAt(token, fastMs, true, 0.90, false, 0.84, "ARRHYTHMIA");
        alertService.evaluateProcessed(m1);
        alertService.evaluateProcessed(m1);

        var m2 = TestFixtures.processedAt(token, fastMs + 2_000L, true, 0.92, false, 0.91, "ARRHYTHMIA");
        alertService.evaluateProcessed(m2);
        alertService.evaluateProcessed(m2);

        var rows = clinicalAlertRepository.findByPatientIdOrderByCreatedAtDesc(patient.getId());
        assertThat(rows).hasSize(2);
        ClinicalAlert newest = rows.getFirst();
        ClinicalAlert previous = rows.getLast();
        assertThat(newest.getId()).isNotEqualTo(oldAcked.getId());
        assertThat(newest.isAcknowledged()).isFalse();
        assertThat(newest.getTriggerCount()).isEqualTo(2);
        assertThat(newest.getMaxConfidence()).isEqualTo(0.91);
        assertThat(newest.getCreatedAt()).isBetween(now.minusSeconds(10), now.plusSeconds(10));
        assertThat(previous.getId()).isEqualTo(oldAcked.getId());
        assertThat(previous.isAcknowledged()).isTrue();
        assertThat(previous.getTriggerCount()).isEqualTo(1);
    }

    @Test
    void acknowledge_missingAlert_notFound() throws Exception {
        User doctor = persistDoctor("alerts2@test.local", "Doctor123!");
        PatientProfile patient = persistPatient(doctor, "Alert Patient 2", UUID.randomUUID());

        mockMvc.perform(post("/api/patients/" + patient.getId() + "/alerts/"
                        + UUID.randomUUID() + "/ack")
                        .header("Authorization", bearer(doctor)))
                .andExpect(status().isNotFound());
    }

    @Test
    void listAlerts_foreignDoctor_forbidden() throws Exception {
        User owner = persistDoctor("aowner@test.local", "Doctor123!");
        User other = persistDoctor("aother@test.local", "Doctor123!");
        PatientProfile patient = persistPatient(owner, "Owned", UUID.randomUUID());

        mockMvc.perform(get("/api/patients/" + patient.getId() + "/alerts")
                        .header("Authorization", bearer(other)))
                .andExpect(status().isForbidden());
    }
}
