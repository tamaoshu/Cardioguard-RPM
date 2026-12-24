package ua.ztu.cardioguard.api;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.delete;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.patch;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import java.util.UUID;
import org.junit.jupiter.api.Test;
import org.springframework.http.MediaType;
import ua.ztu.cardioguard.domain.PatientProfile;
import ua.ztu.cardioguard.domain.User;
import ua.ztu.cardioguard.support.AbstractIntegrationTest;
import ua.ztu.cardioguard.support.TestFixtures;

class PatientApiIT extends AbstractIntegrationTest {

    @Test
    void createAndListPatients_forAssignedDoctor() throws Exception {
        User doctor = persistDoctor("patients@test.local", "Doctor123!");

        String body = mockMvc.perform(post("/api/patients")
                        .header("Authorization", bearer(doctor))
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("""
                                {
                                  "fullName":"Alice Patient",
                                  "medicalHistory":"HTN",
                                  "birthYear":1988,
                                  "biologicalSex":"F",
                                  "alertThreshold":0.72
                                }
                                """))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.fullName").value("Alice Patient"))
                .andExpect(jsonPath("$.telemetryToken").isNotEmpty())
                .andExpect(jsonPath("$.alertThreshold").value(0.72))
                .andReturn()
                .getResponse()
                .getContentAsString();

        assertThat(body).contains("Alice Patient");

        mockMvc.perform(get("/api/patients").header("Authorization", bearer(doctor)))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$[0].fullName").value("Alice Patient"));
    }

    @Test
    void createPatient_withoutThreshold_appliesServerDefault050() throws Exception {
        User doctor = persistDoctor("default-thr@test.local", "Doctor123!");

        mockMvc.perform(post("/api/patients")
                        .header("Authorization", bearer(doctor))
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("""
                                {
                                  "fullName":"Default Threshold Patient",
                                  "birthYear":1992,
                                  "biologicalSex":"M"
                                }
                                """))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.alertThreshold").value(0.50));
    }

    @Test
    void getPatient_foreignDoctor_forbidden() throws Exception {
        User owner = persistDoctor("owner@test.local", "Doctor123!");
        User other = persistDoctor("other@test.local", "Doctor123!");
        PatientProfile patient = persistPatient(owner, "Owned", UUID.randomUUID());

        mockMvc.perform(get("/api/patients/" + patient.getId())
                        .header("Authorization", bearer(other)))
                .andExpect(status().isForbidden())
                .andExpect(jsonPath("$.error").value("Access to patient denied"));
    }

    @Test
    void getPatient_admin_canAccessAny() throws Exception {
        User owner = persistDoctor("owner2@test.local", "Doctor123!");
        User admin = persistAdmin("admin@test.local", "Admin123!");
        PatientProfile patient = persistPatient(owner, "AdminVisible", UUID.randomUUID());

        mockMvc.perform(get("/api/patients/" + patient.getId())
                        .header("Authorization", bearer(admin)))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.fullName").value("AdminVisible"));
    }

    @Test
    void updateThreshold_validAndInvalid() throws Exception {
        User doctor = persistDoctor("thr@test.local", "Doctor123!");
        PatientProfile patient = persistPatient(doctor, "Thr Patient", UUID.randomUUID());

        mockMvc.perform(patch("/api/patients/" + patient.getId() + "/threshold")
                        .header("Authorization", bearer(doctor))
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("""
                                {"alertThreshold":0.80}
                                """))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.alertThreshold").value(0.80));

        mockMvc.perform(patch("/api/patients/" + patient.getId() + "/threshold")
                        .header("Authorization", bearer(doctor))
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("""
                                {"alertThreshold":0.05}
                                """))
                .andExpect(status().isBadRequest());
    }

    @Test
    void deletePatient_ownerSucceeds_otherDoctorForbidden() throws Exception {
        User doctor = persistDoctor("del@test.local", "Doctor123!");
        User other = persistDoctor("del-other@test.local", "Doctor123!");
        PatientProfile patient = persistPatient(doctor, "To Delete", UUID.randomUUID());

        mockMvc.perform(delete("/api/patients/" + patient.getId())
                        .header("Authorization", bearer(other)))
                .andExpect(status().isForbidden());

        mockMvc.perform(delete("/api/patients/" + patient.getId())
                        .header("Authorization", bearer(doctor)))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.patientId").value(patient.getId().toString()))
                .andExpect(jsonPath("$.alertsDeleted").value(0))
                .andExpect(jsonPath("$.reportsDeleted").value(0));

        mockMvc.perform(get("/api/patients/" + patient.getId())
                        .header("Authorization", bearer(doctor)))
                .andExpect(status().isForbidden());

        mockMvc.perform(get("/api/patients").header("Authorization", bearer(doctor)))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$[?(@.id=='" + patient.getId() + "')]").isEmpty());
    }

    @Test
    void clearDemoRecords_onlyForSeededToken() throws Exception {
        User doctor = persistDoctor("demo@test.local", "Doctor123!");
        PatientProfile demo = persistPatient(doctor, "Demo", TestFixtures.DEMO_TELEMETRY_TOKEN);
        PatientProfile other = persistPatient(doctor, "Other", UUID.randomUUID());

        mockMvc.perform(delete("/api/patients/" + demo.getId() + "/demo-records")
                        .header("Authorization", bearer(doctor)))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.alertsDeleted").value(0))
                .andExpect(jsonPath("$.reportsDeleted").value(0));

        mockMvc.perform(delete("/api/patients/" + other.getId() + "/demo-records")
                        .header("Authorization", bearer(doctor)))
                .andExpect(status().isForbidden());
    }

    @Test
    void createPatient_validationFailure() throws Exception {
        User doctor = persistDoctor("val@test.local", "Doctor123!");

        mockMvc.perform(post("/api/patients")
                        .header("Authorization", bearer(doctor))
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("""
                                {"fullName":"","birthYear":1800,"biologicalSex":""}
                                """))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.fields").isMap());
    }

    @Test
    void unauthenticated_rejected() throws Exception {
        mockMvc.perform(get("/api/patients"))
                .andExpect(result -> assertThat(result.getResponse().getStatus()).isIn(401, 403));
    }
}
