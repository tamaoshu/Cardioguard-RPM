package ua.ztu.cardioguard.service;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import java.util.Map;
import java.util.UUID;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.http.HttpStatus;
import org.springframework.web.server.ResponseStatusException;
import ua.ztu.cardioguard.domain.PatientProfile;
import ua.ztu.cardioguard.domain.Role;
import ua.ztu.cardioguard.domain.User;
import ua.ztu.cardioguard.repository.ClinicalAlertRepository;
import ua.ztu.cardioguard.repository.ClinicalReportRepository;
import ua.ztu.cardioguard.security.UserPrincipal;
import ua.ztu.cardioguard.support.TestFixtures;

class DemoPatientResetServiceTest {

    private PatientService patientService;
    private ClinicalAlertRepository clinicalAlertRepository;
    private ClinicalReportRepository clinicalReportRepository;
    private AlertService alertService;
    private DemoPatientResetService resetService;
    private User doctor;
    private UserPrincipal principal;

    @BeforeEach
    void setUp() {
        patientService = mock(PatientService.class);
        clinicalAlertRepository = mock(ClinicalAlertRepository.class);
        clinicalReportRepository = mock(ClinicalReportRepository.class);
        alertService = mock(AlertService.class);
        resetService = new DemoPatientResetService(
                patientService,
                clinicalAlertRepository,
                clinicalReportRepository,
                alertService,
                TestFixtures.properties()
        );
        doctor = TestFixtures.user(UUID.randomUUID(), "doc@test.local", Role.ROLE_DOCTOR);
        principal = TestFixtures.principal(doctor);
    }

    @Test
    void clearDemoRecords_forDemoToken_deletesAndResetsCounter() {
        PatientProfile demo = TestFixtures.patient(
                UUID.randomUUID(), doctor, TestFixtures.DEMO_TELEMETRY_TOKEN, 0.70);
        when(patientService.loadOwned(demo.getId(), principal)).thenReturn(demo);
        when(clinicalAlertRepository.deleteByPatientId(demo.getId())).thenReturn(3L);
        when(clinicalReportRepository.deleteByPatientId(demo.getId())).thenReturn(1L);

        Map<String, Object> result = resetService.clearDemoRecords(demo.getId(), principal);

        assertThat(result.get("alertsDeleted")).isEqualTo(3L);
        assertThat(result.get("reportsDeleted")).isEqualTo(1L);
        assertThat(result.get("telemetryToken")).isEqualTo(TestFixtures.DEMO_TELEMETRY_TOKEN);
        verify(alertService).resetConsecutiveCritical(TestFixtures.DEMO_TELEMETRY_TOKEN);
    }

    @Test
    void clearDemoRecords_nonDemoPatient_forbidden() {
        PatientProfile other = TestFixtures.patient(
                UUID.randomUUID(), doctor, UUID.randomUUID(), 0.70);
        when(patientService.loadOwned(other.getId(), principal)).thenReturn(other);

        assertThatThrownBy(() -> resetService.clearDemoRecords(other.getId(), principal))
                .isInstanceOf(ResponseStatusException.class)
                .satisfies(ex -> {
                    ResponseStatusException rse = (ResponseStatusException) ex;
                    assertThat(rse.getStatusCode()).isEqualTo(HttpStatus.FORBIDDEN);
                    assertThat(rse.getReason()).contains("seeded demo patient");
                });
    }
}
