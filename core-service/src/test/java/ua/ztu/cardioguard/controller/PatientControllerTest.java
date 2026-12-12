package ua.ztu.cardioguard.controller;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.UUID;
import org.junit.jupiter.api.Test;
import ua.ztu.cardioguard.domain.Role;
import ua.ztu.cardioguard.domain.User;
import ua.ztu.cardioguard.security.UserPrincipal;
import ua.ztu.cardioguard.service.AlertService;
import ua.ztu.cardioguard.service.DemoPatientResetService;
import ua.ztu.cardioguard.service.PatientService;
import ua.ztu.cardioguard.support.TestFixtures;

class PatientControllerTest {

    @Test
    void delete_resetsConsecutiveCriticalWhenTokenPresent() {
        PatientService patientService = mock(PatientService.class);
        DemoPatientResetService demo = mock(DemoPatientResetService.class);
        AlertService alertService = mock(AlertService.class);
        PatientController controller = new PatientController(patientService, demo, alertService);

        User doctor = TestFixtures.user(UUID.randomUUID(), "d@t.l", Role.ROLE_DOCTOR);
        UserPrincipal principal = TestFixtures.principal(doctor);
        UUID patientId = UUID.randomUUID();
        UUID token = UUID.randomUUID();
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("patientId", patientId);
        result.put("telemetryToken", token);
        when(patientService.delete(patientId, principal)).thenReturn(result);

        Map<String, Object> response = controller.delete(patientId, principal);

        assertThat(response).isSameAs(result);
        verify(alertService).resetConsecutiveCritical(token);
    }
}
