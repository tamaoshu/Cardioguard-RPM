package ua.ztu.cardioguard.compliance;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import java.util.UUID;
import org.junit.jupiter.api.Test;
import ua.ztu.cardioguard.domain.AuditLog;
import ua.ztu.cardioguard.domain.PatientProfile;
import ua.ztu.cardioguard.domain.User;
import ua.ztu.cardioguard.support.AbstractIntegrationTest;

class AuditAspectIT extends AbstractIntegrationTest {

    @Test
    void viewPatient_writesSuccessAudit() throws Exception {
        User doctor = persistDoctor("audit-ok@test.local", "Doctor123!");
        PatientProfile patient = persistPatient(doctor, "Audited", UUID.randomUUID());

        mockMvc.perform(get("/api/patients/" + patient.getId())
                        .header("Authorization", bearer(doctor)))
                .andExpect(status().isOk());

        AuditLog log = auditLogRepository.findAll().stream()
                .filter(a -> "VIEW_PATIENT".equals(a.getActionType()))
                .findFirst()
                .orElseThrow();

        assertThat(log.getActorUserId()).isEqualTo(doctor.getId());
        assertThat(log.getTargetResourceId()).isEqualTo(patient.getId().toString());
        assertThat(log.getStatus()).isEqualTo("SUCCESS");
        assertThat(log.getIpAddress()).isNotBlank();
    }

    @Test
    void forbiddenAccess_writesForbiddenAudit() throws Exception {
        User owner = persistDoctor("audit-owner@test.local", "Doctor123!");
        User other = persistDoctor("audit-other@test.local", "Doctor123!");
        PatientProfile patient = persistPatient(owner, "Secret", UUID.randomUUID());

        mockMvc.perform(get("/api/patients/" + patient.getId())
                        .header("Authorization", bearer(other)))
                .andExpect(status().isForbidden());

        AuditLog log = auditLogRepository.findAll().stream()
                .filter(a -> "VIEW_PATIENT".equals(a.getActionType()))
                .findFirst()
                .orElseThrow();

        assertThat(log.getActorUserId()).isEqualTo(other.getId());
        assertThat(log.getStatus()).isEqualTo("FORBIDDEN");
    }
}
