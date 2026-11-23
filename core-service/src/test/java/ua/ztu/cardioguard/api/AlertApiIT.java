package ua.ztu.cardioguard.api;

import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import java.time.OffsetDateTime;
import java.time.ZoneOffset;
import java.util.UUID;
import org.junit.jupiter.api.Test;
import ua.ztu.cardioguard.domain.ClinicalAlert;
import ua.ztu.cardioguard.domain.PatientProfile;
import ua.ztu.cardioguard.domain.User;
import ua.ztu.cardioguard.support.AbstractIntegrationTest;

class AlertApiIT extends AbstractIntegrationTest {

    @Test
    void listAndAcknowledgeAlert() throws Exception {
        User doctor = persistDoctor("alerts@test.local", "Doctor123!");
        PatientProfile patient = persistPatient(doctor, "Alert Patient", UUID.randomUUID());

        ClinicalAlert alert = new ClinicalAlert();
        alert.setPatient(patient);
        alert.setDetectedClass("ARRHYTHMIA");
        alert.setConfidence(0.91);
        alert.setHrBpm(130);
        alert.setSdnnMs(35);
        alert.setRmssdMs(22);
        alert.setSqiScore(0.82);
        alert.setAcknowledged(false);
        alert.setCreatedAt(OffsetDateTime.now(ZoneOffset.UTC));
        alert = clinicalAlertRepository.save(alert);

        mockMvc.perform(get("/api/patients/" + patient.getId() + "/alerts")
                        .header("Authorization", bearer(doctor)))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$[0].id").value(alert.getId().toString()))
                .andExpect(jsonPath("$[0].acknowledged").value(false));

        mockMvc.perform(post("/api/patients/" + patient.getId() + "/alerts/"
                        + alert.getId() + "/ack")
                        .header("Authorization", bearer(doctor)))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.acknowledged").value(true));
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
