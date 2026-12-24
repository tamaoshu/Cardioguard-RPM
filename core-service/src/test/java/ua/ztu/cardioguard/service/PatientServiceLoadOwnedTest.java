package ua.ztu.cardioguard.service;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import java.util.Optional;
import java.util.UUID;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.http.HttpStatus;
import org.springframework.web.server.ResponseStatusException;
import ua.ztu.cardioguard.domain.PatientProfile;
import ua.ztu.cardioguard.domain.Role;
import ua.ztu.cardioguard.domain.User;
import ua.ztu.cardioguard.repository.PatientProfileRepository;
import ua.ztu.cardioguard.repository.UserRepository;
import ua.ztu.cardioguard.security.UserPrincipal;
import ua.ztu.cardioguard.support.TestFixtures;

class PatientServiceLoadOwnedTest {

    private PatientProfileRepository patientProfileRepository;
    private PatientService patientService;
    private User doctorA;
    private User doctorB;
    private User admin;
    private PatientProfile patientOfA;

    @BeforeEach
    void setUp() {
        patientProfileRepository = mock(PatientProfileRepository.class);
        UserRepository userRepository = mock(UserRepository.class);
        PiiCryptoService piiCryptoService = mock(PiiCryptoService.class);
        patientService = new PatientService(
                patientProfileRepository,
                mock(ua.ztu.cardioguard.repository.ClinicalAlertRepository.class),
                mock(ua.ztu.cardioguard.repository.ClinicalReportRepository.class),
                userRepository,
                piiCryptoService,
                TestFixtures.properties()
        );

        doctorA = TestFixtures.user(UUID.randomUUID(), "a@test.local", Role.ROLE_DOCTOR);
        doctorB = TestFixtures.user(UUID.randomUUID(), "b@test.local", Role.ROLE_DOCTOR);
        admin = TestFixtures.user(UUID.randomUUID(), "admin@test.local", Role.ROLE_ADMIN);
        patientOfA = TestFixtures.patient(
                UUID.randomUUID(), doctorA, UUID.randomUUID(), 0.70);
    }

    @Test
    void loadOwned_ownerDoctor_returnsPatient() {
        when(patientProfileRepository.findByIdAndAssignedDoctorId(
                patientOfA.getId(), doctorA.getId()))
                .thenReturn(Optional.of(patientOfA));

        PatientProfile loaded = patientService.loadOwned(
                patientOfA.getId(), TestFixtures.principal(doctorA));

        assertThat(loaded).isSameAs(patientOfA);
    }

    @Test
    void loadOwned_otherDoctor_forbidden() {
        when(patientProfileRepository.findByIdAndAssignedDoctorId(
                patientOfA.getId(), doctorB.getId()))
                .thenReturn(Optional.empty());

        assertThatThrownBy(() -> patientService.loadOwned(
                patientOfA.getId(), TestFixtures.principal(doctorB)))
                .isInstanceOf(ResponseStatusException.class)
                .satisfies(ex -> {
                    ResponseStatusException rse = (ResponseStatusException) ex;
                    assertThat(rse.getStatusCode()).isEqualTo(HttpStatus.FORBIDDEN);
                    assertThat(rse.getReason()).contains("Access to patient denied");
                });
    }

    @Test
    void loadOwned_admin_bypassesOwnership() {
        when(patientProfileRepository.findById(patientOfA.getId()))
                .thenReturn(Optional.of(patientOfA));

        PatientProfile loaded = patientService.loadOwned(
                patientOfA.getId(), TestFixtures.principal(admin));

        assertThat(loaded).isSameAs(patientOfA);
    }

    @Test
    void loadOwned_adminMissingPatient_notFound() {
        UUID missing = UUID.randomUUID();
        when(patientProfileRepository.findById(missing)).thenReturn(Optional.empty());

        assertThatThrownBy(() -> patientService.loadOwned(missing, TestFixtures.principal(admin)))
                .isInstanceOf(ResponseStatusException.class)
                .satisfies(ex -> assertThat(((ResponseStatusException) ex).getStatusCode())
                        .isEqualTo(HttpStatus.NOT_FOUND));
    }

    @Test
    void requireByTelemetryToken_unknown_notFound() {
        UUID token = UUID.randomUUID();
        when(patientProfileRepository.findByTelemetryToken(token)).thenReturn(Optional.empty());

        assertThatThrownBy(() -> patientService.requireByTelemetryToken(token))
                .isInstanceOf(ResponseStatusException.class)
                .satisfies(ex -> assertThat(((ResponseStatusException) ex).getStatusCode())
                        .isEqualTo(HttpStatus.NOT_FOUND));
    }

    @Test
    void normalizeThreshold_percentFormAcceptedViaUpdatePath() {
        when(patientProfileRepository.findByIdAndAssignedDoctorId(
                patientOfA.getId(), doctorA.getId()))
                .thenReturn(Optional.of(patientOfA));
        when(patientProfileRepository.save(patientOfA)).thenAnswer(inv -> inv.getArgument(0));
        UserPrincipal principal = TestFixtures.principal(doctorA);

        var response = patientService.updateThreshold(
                patientOfA.getId(),
                new ua.ztu.cardioguard.dto.PatientDtos.UpdateThresholdRequest(75.0),
                principal);

        assertThat(response.alertThreshold()).isEqualTo(0.75);
    }

    @Test
    void normalizeThreshold_outOfRange_badRequest() {
        when(patientProfileRepository.findByIdAndAssignedDoctorId(
                patientOfA.getId(), doctorA.getId()))
                .thenReturn(Optional.of(patientOfA));

        assertThatThrownBy(() -> patientService.updateThreshold(
                patientOfA.getId(),
                new ua.ztu.cardioguard.dto.PatientDtos.UpdateThresholdRequest(0.10),
                TestFixtures.principal(doctorA)))
                .isInstanceOf(ResponseStatusException.class)
                .satisfies(ex -> assertThat(((ResponseStatusException) ex).getStatusCode())
                        .isEqualTo(HttpStatus.BAD_REQUEST));
    }

    @Test
    void normalizeThreshold_belowFloor_badRequest() {
        when(patientProfileRepository.findByIdAndAssignedDoctorId(
                patientOfA.getId(), doctorA.getId()))
                .thenReturn(Optional.of(patientOfA));

        assertThatThrownBy(() -> patientService.updateThreshold(
                patientOfA.getId(),
                new ua.ztu.cardioguard.dto.PatientDtos.UpdateThresholdRequest(0.30),
                TestFixtures.principal(doctorA)))
                .isInstanceOf(ResponseStatusException.class)
                .satisfies(ex -> assertThat(((ResponseStatusException) ex).getStatusCode())
                        .isEqualTo(HttpStatus.BAD_REQUEST));
    }

    @Test
    void normalizeThreshold_floorAccepted() {
        when(patientProfileRepository.findByIdAndAssignedDoctorId(
                patientOfA.getId(), doctorA.getId()))
                .thenReturn(Optional.of(patientOfA));
        when(patientProfileRepository.save(patientOfA)).thenAnswer(inv -> inv.getArgument(0));

        var response = patientService.updateThreshold(
                patientOfA.getId(),
                new ua.ztu.cardioguard.dto.PatientDtos.UpdateThresholdRequest(0.35),
                TestFixtures.principal(doctorA));

        assertThat(response.alertThreshold()).isEqualTo(0.35);
    }
}
