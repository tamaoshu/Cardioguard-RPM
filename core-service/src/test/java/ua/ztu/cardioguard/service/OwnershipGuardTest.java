package ua.ztu.cardioguard.service;

import static org.assertj.core.api.Assertions.assertThatCode;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.util.UUID;
import org.junit.jupiter.api.Test;
import org.springframework.http.HttpStatus;
import org.springframework.web.server.ResponseStatusException;
import ua.ztu.cardioguard.domain.Role;
import ua.ztu.cardioguard.domain.User;
import ua.ztu.cardioguard.support.TestFixtures;

class OwnershipGuardTest {

    private final OwnershipGuard guard = new OwnershipGuard();

    @Test
    void adminAlwaysAllowed() {
        User admin = TestFixtures.user(UUID.randomUUID(), "admin@test.local", Role.ROLE_ADMIN);
        User doctor = TestFixtures.user(UUID.randomUUID(), "doc@test.local", Role.ROLE_DOCTOR);
        var patient = TestFixtures.patient(UUID.randomUUID(), doctor, UUID.randomUUID(), 0.7);

        assertThatCode(() -> guard.requirePatientOwner(patient, TestFixtures.principal(admin)))
                .doesNotThrowAnyException();
    }

    @Test
    void ownerDoctorAllowed() {
        User doctor = TestFixtures.user(UUID.randomUUID(), "doc@test.local", Role.ROLE_DOCTOR);
        var patient = TestFixtures.patient(UUID.randomUUID(), doctor, UUID.randomUUID(), 0.7);

        assertThatCode(() -> guard.requirePatientOwner(patient, TestFixtures.principal(doctor)))
                .doesNotThrowAnyException();
    }

    @Test
    void foreignDoctorForbidden() {
        User owner = TestFixtures.user(UUID.randomUUID(), "owner@test.local", Role.ROLE_DOCTOR);
        User other = TestFixtures.user(UUID.randomUUID(), "other@test.local", Role.ROLE_DOCTOR);
        var patient = TestFixtures.patient(UUID.randomUUID(), owner, UUID.randomUUID(), 0.7);

        assertThatThrownBy(() -> guard.requirePatientOwner(patient, TestFixtures.principal(other)))
                .isInstanceOf(ResponseStatusException.class)
                .satisfies(ex -> assertThatStatus((ResponseStatusException) ex, HttpStatus.FORBIDDEN));
    }

    private static void assertThatStatus(ResponseStatusException ex, HttpStatus expected) {
        org.assertj.core.api.Assertions.assertThat(ex.getStatusCode()).isEqualTo(expected);
    }
}
